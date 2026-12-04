//! xksm-tui: terminal management interface for XKS-Memory (std only: term.rs + termshim.c is
//! the whole terminal layer, no terminal crates).
//! Views: 1 Sessions (per harness, their turns), 2 Search (recall or words, three scopes),
//! 3 Memories (every namespace, newest first), 4 Embedding (word-vector table, port,
//! coverage), 5 Store (file, SIMD tier, cache, logging per harness), 6 Backup (local live-safe
//! snapshot, verify, merge, session export, private GitHub backup guidance).
//! Live: the store's change counter is polled every 200 ms and everything on screen reloads
//! when an agent or another process commits. `--script` runs a key script headless
//! (tests/tui_golden.sh).
//! Store: argv[1], else $XKSM_STORE, else ROOT/.index/agents.xksm with ROOT = $XKSM_HOME or
//! ~/XKS-memories (as the xksm CLI); session files live under ROOT.
mod ffi;
mod store;
mod term;

use ffi::xksm_verify_report;
use std::path::Path;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;
use store::{uri_parts, BackupReport, BuildReport, Hit, Memory, NsCount, Session, Store};
use term::{
    list, paragraph, paragraph_height, str_width, InputReader, Item, Key, Rect, Screen, Sel, Style,
    CYAN, DARK, GRAY, GREEN, MAGENTA, RED, YELLOW,
};

const PAGE: usize = 200;
const POLL_MS: i32 = 200; /* key wait per loop = the longest a store change waits to show */
const TUI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// test mode (--script): measured durations print as # so screen snapshots are exact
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

fn home() -> String {
    std::env::var("HOME").unwrap_or_default()
}

/// the memory root: $XKSM_HOME, else ~/XKS-memories (as the xksm CLI)
fn memory_root() -> String {
    match std::env::var("XKSM_HOME") {
        Ok(p) if !p.is_empty() => p,
        _ => format!("{}/XKS-memories", home()),
    }
}

/// the index: $XKSM_STORE, else ROOT/.index/agents.xksm
fn default_store() -> String {
    match std::env::var("XKSM_STORE") {
        Ok(p) if !p.is_empty() => p,
        _ => format!("{}/.index/agents.xksm", memory_root()),
    }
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
        Some(rest) => format!("{}/{rest}", home()),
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

// ---- application state -----------------------------------------------------------------------
#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Sessions,
    Search,
    Memories,
    Embedding,
    Store,
    Backup,
}
const TABS: [Tab; 6] = [
    Tab::Sessions,
    Tab::Search,
    Tab::Memories,
    Tab::Embedding,
    Tab::Store,
    Tab::Backup,
];
const TAB_NAMES: [&str; 6] = [
    "1 Sessions",
    "2 Search",
    "3 Memories",
    "4 Embedding",
    "5 Store",
    "6 Backup",
];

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

#[derive(PartialEq)]
enum Input {
    None,
    Query,
    Port,
    Note,
    Import,
    Merge,
}

enum Confirm {
    None,
    ForgetSession { harness: String, id: String, turns: i64, memories: usize },
    DeleteMemory { id: i64, ns: String },
}

/// background job for slow store operations so the UI stays responsive with live elapsed time
enum BgResult {
    Build(Result<BuildReport, String>),
    VerifyStore(Result<(i64, xksm_verify_report), String>),
    VerifyBackup(String, Result<(i64, xksm_verify_report), String>),
    Backup(String, Result<BackupReport, String>),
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

/// figures shown in the header and the Embedding / Store views, read once per store change
/// (not once per frame)
#[derive(Default)]
struct Snap {
    total: i64,
    built: usize,
    dim: usize,
    port: String,
    harness: Vec<(String, i64, i64, bool)>, // name, dialogue, trace, paused
    size: u64,
    mode: u32,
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
    // search
    query: String,
    mode: SearchMode,
    scope: Scope,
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
    // backup tab
    backups: Vec<BackupFile>,
    backup_state: Sel,
    last_backup: Option<(String, BackupReport)>,
    backup_verified: Option<(String, i64, xksm_verify_report)>,
    // detail, input, confirm, background job
    detail: Option<Memory>,
    detail_gone: bool, // deleted by another process while open
    detail_hash: Option<HashInfo>,
    verified: Option<(i64, xksm_verify_report)>, // last integrity check: when, result
    sort_new: bool,                              // search results newest first instead of by relevance
    detail_scroll: u16,
    input: Input,
    buf: String,
    cursor: usize,
    confirm: Confirm,
    harness_state: Sel,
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
    text: String,                            // the stored checksum, hex
    text_ok: bool,                           // the text as read now hashes to it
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
    HashInfo {
        text: hex(&m.checksum),
        text_ok: Store::sha256(m.text.as_bytes()) == m.checksum,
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
/// empty), the selection stays on the same memory id; a selection on the newest end (the last
/// row with `follow_tail`, else the first) stays on that end as rows arrive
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

impl App {
    fn new(st: Store) -> App {
        let mut a = App {
            st,
            tab: Tab::Sessions,
            status: "? help  q quit  Tab or 1-6 views  Enter open  a live updates on/off".into(),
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
            results: vec![],
            res_state: Sel::default(),
            nss: vec![],
            ns_state: Sel::default(),
            mems: vec![],
            mems_of: None,
            mem_state: Sel::default(),
            mems_focus: false,
            mems_done: false,
            backups: vec![],
            backup_state: Sel::default(),
            last_backup: None,
            backup_verified: None,
            detail: None,
            detail_gone: false,
            detail_hash: None,
            verified: None,
            sort_new: false,
            detail_scroll: 0,
            input: Input::None,
            buf: String::new(),
            cursor: 0,
            confirm: Confirm::None,
            harness_state: Sel::default(),
            bg_job: None,
        };
        a.change = a.st.change_counter();
        a.reload_sessions();
        a.reload_ns();
        a.reload_snap();
        a.reload_backups();
        /* the screen shows memories from the start: the newest session's turns and the first
         * namespace's memories, newest first, without a key pressed */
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

    /// reload the session list, keeping the selected session (by harness + id); a selection on
    /// the newest session (the top) stays on the top, so a session that starts is followed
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
                let bad_harness = match self.harness_state.selected() {
                    Some(i) => i >= self.harnesses.len(),
                    None => true,
                };
                if bad_harness {
                    self.harness_state.select(if self.harnesses.is_empty() { None } else { Some(0) });
                }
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

    /// the figures of the header, Embedding and Store views
    fn reload_snap(&mut self) {
        let (built, dim) = self.st.table();
        let meta = std::fs::metadata(&self.st.path).ok();
        let harness = self
            .harnesses
            .iter()
            .map(|h| {
                (
                    h.clone(),
                    self.st.count(Some(h)),
                    self.st.count(Some(&format!("{h}-trace"))),
                    self.st.paused(h),
                )
            })
            .collect();
        self.snap = Snap {
            total: self.st.count(None),
            built,
            dim,
            port: self.st.port(),
            harness,
            size: meta.as_ref().map(|m| m.len()).unwrap_or(0),
            mode: meta
                .as_ref()
                .map(|m| {
                    use std::os::unix::fs::PermissionsExt;
                    m.permissions().mode() & 0o777
                })
                .unwrap_or(0),
        };
        self.change = self.st.change_counter();
    }

    /// scan $XKSM_HOME/.backups/ for local .xksm backup snapshots, newest filename first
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
                if !name.ends_with(".xksm") {
                    continue;
                }
                let Ok(meta) = ent.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                use std::os::unix::fs::PermissionsExt;
                list_b.push(BackupFile {
                    name: name.to_string(),
                    path: p.to_string_lossy().into_owned(),
                    size: meta.len(),
                    mode: meta.permissions().mode() & 0o777,
                });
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
            BgResult::VerifyStore(r) => match r {
                Ok((at, rep)) => {
                    let bad = rep.memory_bad + rep.source_bad + rep.file_bad + rep.file_missing;
                    self.status = if bad == 0 {
                        format!(
                            "verified: every SHA-256 matches ({} memories, {} sources, {} files)",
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
                        "backup written to {path} ({} bytes, sha256 {}, {})",
                        rep.bytes,
                        take_chars(&hex(&rep.sha256), 12),
                        fmt_s(rep.seconds)
                    );
                    self.last_backup = Some((path, rep));
                    self.reload_backups();
                    self.reload_snap();
                }
                Err(e) => self.status = format!("backup: {e}"),
            },
        }
    }

    /// poll background job; returns true when screen should redraw (completed or elapsed tick)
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
            Err(mpsc::TryRecvError::Empty) => true, /* redraw elapsed timer */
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

    fn trigger_verify_store(&mut self) {
        let path = self.st.path.clone();
        let root = memory_root();
        self.spawn_bg("verifying every SHA-256", move || {
            let r = Store::open(&path).and_then(|s| s.verify(Some(&root)).map(|rep| (clock_us(), rep)));
            BgResult::VerifyStore(r)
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

    fn trigger_verify_backup(&mut self) {
        let target = self
            .backup_state
            .selected()
            .and_then(|i| self.backups.get(i))
            .map(|b| b.path.clone())
            .or_else(|| self.last_backup.as_ref().map(|(p, _)| p.clone()));
        let Some(bpath) = target else {
            self.status = "no backup file to verify (press B to create one first)".into();
            return;
        };
        self.spawn_bg("verifying backup SHA-256", move || {
            let r = Store::open(&bpath).and_then(|s| s.verify(None).map(|rep| (clock_us(), rep)));
            BgResult::VerifyBackup(bpath, r)
        });
    }

    /// poll the store's change counter; when anything was committed (an agent turn, a note,
    /// another TUI, a delete) reload everything that is on screen. `force` reloads regardless
    /// (key r). Returns true when the screen needs a redraw.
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
        /* turns: the session being read stays; a preview follows the selected session */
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
        /* a writer committing without pause (a bulk import elsewhere) never keeps this view more
         * than a fifth of the time busy reloading: the next poll waits four reload times */
        self.next_sync = Instant::now() + t0.elapsed() * 4;
        true
    }

    /// the turns of the selected session: `fresh` (Enter) focuses them and starts at the
    /// top; a live reload keeps the selection and marks the turns that are new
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
                /* newest first: the latest turn on top, where new ones arrive */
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

    /// load the first page (fresh) or the next page of the selected namespace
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
                /* focus and the status line are the caller's: a preview takes neither */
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

    /// live reload of the shown namespace: as many rows as were loaded (at least a page), the
    /// newest on top, the selection kept (on top when it was on top)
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

    /// namespaces to query: the selected harness, or every harness when none is selected
    fn scope_ns(&self) -> Vec<Option<String>> {
        if self.scope == Scope::Everything {
            return vec![None];
        }
        let hs: Vec<String> = match self.current_harness() {
            Some(h) => vec![h.to_string()],
            None => self.harnesses.clone(),
        };
        let mut v = vec![];
        for h in hs {
            if self.scope == Scope::WithTrace {
                v.push(Some(format!("{h}-trace")));
            }
            v.push(Some(h));
        }
        if v.is_empty() {
            v.push(None); /* no harness sessions yet: the whole store */
        }
        v
    }

    fn run_search(&mut self) {
        self.search(false);
    }

    /// run the query; `live` (a store change) keeps the selection, marks new hits and leaves
    /// the status line alone
    fn search(&mut self, live: bool) {
        if self.query.trim().is_empty() {
            return;
        }
        let t0 = Instant::now();
        let mut hits: Vec<Hit> = vec![];
        for ns in self.scope_ns() {
            let r = match self.mode {
                SearchMode::Recall => self.st.recall(&self.query, ns.as_deref(), 30),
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
        /* several lists (one per namespace): merge by score, best first */
        hits.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(30);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let was: std::collections::HashSet<i64> = self.results.iter().map(|r| r.hit.id).collect();
        let sel_id = self.res_state.selected().and_then(|i| self.results.get(i)).map(|r| r.hit.id);
        self.results = hits
            .into_iter()
            .filter_map(|h| {
                let m = self.st.memory(h.id)?;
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
            /* newest first by event time, ties by id (the order of the Memories view) */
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
                "{} results in {} ({}, {})",
                self.results.len(),
                fmt_ms(ms),
                if self.mode == SearchMode::Recall {
                    "recall: words + meaning"
                } else {
                    "words: BM25"
                },
                scope_name(self.scope)
            );
        }
    }

    fn open_detail(&mut self, id: i64) {
        self.detail = self.st.memory(id);
        self.detail_hash = self.detail.as_ref().map(|m| hash_info(&self.st, m));
        self.detail_scroll = 0;
        self.detail_gone = false;
    }

    /// embed what is new, report it in the status line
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
        /* the export holds private conversation text: enforce mode 0600 even on overwrite */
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
        Scope::WithTrace => "dialogue + tool calls, results, thinking",
        Scope::Everything => "every harness and document",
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
    let mut x = inner.x + 1;
    let sep = if top.w < 90 { "|" } else { " | " };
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
        Tab::Search => draw_search(scr, a, mid),
        Tab::Memories => draw_memories(scr, a, mid),
        Tab::Embedding => draw_embedding(scr, a, mid),
        Tab::Store => draw_store(scr, a, mid),
        Tab::Backup => draw_backup(scr, a, mid),
    }
    let keys = if a.input != Input::None {
        "type, Left/Right/Home/End move, Backspace/Del/Ctrl-W/Ctrl-U edit, Enter accept, Esc cancel"
    } else if !matches!(a.confirm, Confirm::None) {
        "y confirm, any other key cancels"
    } else if a.detail.is_some() {
        "j k / PgUp PgDn scroll  d delete this memory  Esc close"
    } else {
        match a.tab {
            Tab::Sessions => "Enter turns / open  Left back  h harness  x forget  e export  n note  ? help",
            Tab::Search => "/ query  m recall|words  s scope  o newest|best first  h harness  Enter open  d delete  n note  ? help",
            Tab::Memories => "Enter memories / open  Left back  d delete  i import file  n note  ? help",
            Tab::Embedding => "b rebuild table  u embed missing  p set port  ? help",
            Tab::Store => "Up Down harness  P pause or resume logging  V verify every hash  ? help",
            Tab::Backup => "B local backup  V verify backup  M merge backup  X export selected session  ? help",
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
    match a.input {
        Input::Query => draw_input(scr, "search query", &a.buf, a.cursor),
        Input::Port => draw_input(scr, "port file path (tools/port_build output)", &a.buf, a.cursor),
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
            "backup .xksm path to merge (deduplicated by namespace + SHA-256)",
            &a.buf,
            a.cursor,
        ),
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

/// target namespace of an import: the selected namespace on the Memories tab, unless it belongs
/// to an agent harness (its dialogue or -trace namespace: documents there would be recalled
/// into that harness's prompts); otherwise "documents"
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
        "Your local memory store is empty and ready on this machine (mode 600).",
        "",
        "Quick start:",
        "  n           Add your first timestamped note right here",
        "  3 then i    Import a text, Markdown, JSON, JSONL, or CSV file",
        "  6           Backup tab: live-safe snapshots, verification, and merge",
        "",
        "From your terminal:",
        "  xksm doctor                 Verify binary, hooks, SIMD tier, and permissions",
        "  xksm transcripts            Backfill existing Claude Code sessions",
        "  xksm transcripts --harness agy   Backfill existing AGY sessions",
        "  xksm backup --github        Create an enforced-private GitHub backup repo",
    ];
    for (k, line) in lines.iter().enumerate() {
        let y = i.y + k as u16;
        if y >= i.y + i.h {
            break;
        }
        let st = if k == 2 || k == 7 { Style::fg(CYAN).bold() } else { Style::default() };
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

fn draw_search(scr: &mut Screen, a: &mut App, area: Rect) {
    let (q, res) = area.split_v(3);
    let mode = if a.mode == SearchMode::Recall {
        "recall (words + meaning, port expansion)"
    } else {
        "words (BM25)"
    };
    scr.boxed(q, &format!("Query  [{mode}]  [{}]", scope_name(a.scope)), BORDER);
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

fn draw_embedding(scr: &mut Screen, a: &mut App, area: Rect) {
    let (info, cov) = area.split_v(9);
    let (built, dim) = (a.snap.built, a.snap.dim);
    let live = a.snap.total;
    let port = a.snap.port.clone();
    let growth = if built > 0 { (live as f64 / built as f64 - 1.0) * 100.0 } else { 0.0 };
    scr.boxed(info, "Embedding", BORDER);
    let i = info.inner();
    let lines: [(&str, String); 6] = [
        (
            "Word-vector table  ",
            if built > 0 {
                format!("built from {built} memories, dimension {dim}")
            } else {
                "not built yet (the hooks build it at 200 memories; b builds it now)".into()
            },
        ),
        (
            "",
            format!(
                "  store now holds {live} memories ({growth:+.1} % since the build; the hooks rebuild at +25 %)"
            ),
        ),
        (
            "",
            format!(
                "  count-based: PPMI over word co-occurrence, randomized SVD on host CPU ({}, 4-core pool); no neural model",
                Store::simd_name()
            ),
        ),
        (
            "Port  ",
            if port.is_empty() {
                "none recorded (recall works without expansion; p sets one)".into()
            } else {
                port
            },
        ),
        (
            "",
            "  static word vectors made once offline by an embedding model; used to relate query words to store words".into(),
        ),
        (
            "Recall  ",
            "hybrid: BM25 on the typed query (own thread) + RRF with the lattice vector scan over the port-expanded query".into(),
        ),
    ];
    for (k, (head, text)) in lines.iter().enumerate() {
        let y = i.y + k as u16;
        if y >= i.y + i.h {
            break;
        }
        let used = scr.text(i.x, y, head, i.w, Style::default().bold());
        scr.text(i.x + used, y, text, i.w.saturating_sub(used), Style::default());
    }
    scr.boxed(
        cov,
        "Embedding coverage (memories without a vector have no word known to the table)",
        BORDER,
    );
    let c = cov.inner();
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
    let (info, hs) = area.split_v(8);
    let ci = a.st.cache();
    let (size, mode) = (a.snap.size, a.snap.mode);
    let private = mode & 0o077 == 0;
    scr.boxed(info, "Store", BORDER);
    let i = info.inner();
    let lines = [
        format!("store {}   session files {}", a.st.path, memory_root()),
        format!(
            "library {}, schema {}, SIMD {}, file {:.1} MB",
            Store::version(),
            a.st.schema(),
            Store::simd_name(),
            size as f64 / 1e6
        ),
        format!("{} memories now, {} sessions in view", a.snap.total, a.sessions.len()),
        format!(
            "RAM cache of this process: {} % of records, capacity {}, resident {}, {:.1} MB, hits {}, misses {}",
            ci.percent,
            ci.capacity,
            ci.resident,
            ci.bytes as f64 / 1e6,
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
                "everything stays on this machine; store file mode {mode:o}: {}",
                if private {
                    "private to this user"
                } else {
                    "READABLE BY OTHER USERS (chmod 600 it)"
                }
            ),
            i.w,
            Style::fg(if private { GREEN } else { RED }),
        );
    }
    let integrity = match &a.verified {
        None => (
            "integrity: V recomputes the SHA-256 of every memory, source and session file".to_string(),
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
                    "every SHA-256 matches".to_string()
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
    let items: Vec<Item> = a
        .snap
        .harness
        .iter()
        .map(|(h, dialogue, trace, p)| {
            vec![vec![
                seg(format!("{h:<20}"), Style::fg(CYAN)),
                seg(format!("{dialogue:>9} dialogue  {trace:>9} trace  "), Style::fg(GRAY)),
                seg(
                    if *p { "logging PAUSED" } else { "logging active" },
                    Style::fg(if *p { RED } else { GREEN }),
                ),
            ]]
        })
        .collect();
    scr.boxed(hs, "Harnesses", BORDER);
    list(scr, hs.inner(), &items, &mut a.harness_state, true);
}

fn draw_backup(scr: &mut Screen, a: &mut App, area: Rect) {
    let (info, list_area) = area.split_v(8);
    scr.boxed(info, "Backup and Export", BORDER);
    let i = info.inner();
    let bdir = backups_dir();
    let edir = exports_dir();
    let last_line = match &a.last_backup {
        Some((p, rep)) => (
            format!(
                "last backup: {p} ({:.2} MB, sha256 {}, {})",
                rep.bytes as f64 / 1e6,
                take_chars(&hex(&rep.sha256), 16),
                fmt_s(rep.seconds)
            ),
            Style::fg(GREEN),
        ),
        None => (
            "last backup: none this session (B writes an atomic live-safe WAL-free snapshot, mode 600)".into(),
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
        None => ("backup verify: V verifies the selected snapshot's memories and sources".into(), Style::fg(GRAY)),
    };
    let lines: [(String, Style); 6] = [
        (format!("backups dir: {bdir}   exports dir: {edir}"), Style::default()),
        last_line,
        ver_line,
        (
            "actions: B local backup   V verify backup   M merge from backup   X export selected session".into(),
            Style::fg(CYAN),
        ),
        (
            "GitHub private backup: run `xksm backup --github` from the shell (enforced-private repo only)".into(),
            Style::fg(YELLOW),
        ),
        (
            "never copy a live WAL database with plain cp; always use B or `xksm backup` (VACUUM INTO)".into(),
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
            vec![vec![
                seg(format!("{:<34}", b.name), Style::fg(CYAN)),
                seg(format!("{:>10.2} MB  ", b.size as f64 / 1e6), Style::default()),
                seg(
                    format!("mode {:o}{}", b.mode, if priv_ok { " (private)" } else { " (CHECK PERMS)" }),
                    Style::fg(if priv_ok { GREEN } else { RED }),
                ),
            ]]
        })
        .collect();
    list(scr, list_area.inner(), &items, &mut a.backup_state, true);
}

fn popup(scr: &mut Screen, w: u16, h: u16, title: &str, st: Style) -> Rect {
    let r = scr.area().centered(w, h);
    scr.fill(r, Style::default());
    scr.boxed(r, title, st);
    r.inner()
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
    /* three hash lines, a rule, then the text */
    let ok = Style::fg(GREEN);
    let bad = Style::fg(RED).bold();
    let mut rows: Vec<Vec<(String, Style)>> = vec![];
    if let Some(hi) = hash {
        rows.push(vec![
            seg("memory SHA-256  ", Style::fg(DARK)),
            seg(hi.text.clone(), Style::default()),
            if hi.text_ok {
                seg("  verified: the text hashes to it", ok)
            } else {
                seg("  MISMATCH: the text does not hash to it", bad)
            },
        ]);
        rows.push(match &hi.source {
            Some((sha, n)) => vec![
                seg("source SHA-256  ", Style::fg(DARK)),
                seg(sha.clone(), Style::default()),
                seg(format!("  {n} bytes"), Style::fg(GRAY)),
            ],
            None => vec![
                seg("source          ", Style::fg(DARK)),
                seg("none (a note or a direct memory: the checksum above is its only hash)", Style::fg(GRAY)),
            ],
        });
        rows.push(match &hi.file {
            Some((rel, st)) => vec![
                seg("session file    ", Style::fg(DARK)),
                seg(rel.clone(), Style::default()),
                match st {
                    Ok(true) => seg("  verified: the file hashes to the source", ok),
                    Ok(false) => seg("  DIFFERS from the source (xksm mirror rewrites it)", bad),
                    Err(()) => seg("  MISSING (xksm mirror rewrites it)", bad),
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

    /* keep the cursor visible inside the viewport */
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
    ("Views", "Tab / Shift-Tab or 1-6: Sessions, Search, Memories, Embedding, Store, Backup"),
    ("Move", "Up Down or j k, PgUp PgDn, Home End; Enter opens; Left or Esc goes back"),
    ("Everywhere", "n add a note   a live updates (200 ms poll, new rows +)   r reload   h cycle harness   q quit   ? this help"),
    ("Sessions", "Enter: turns of the session, newest first (new ones arrive on top), Enter again: full text   x forget   e export"),
    ("Search", "/ query   m recall (words + meaning) or words (BM25)   s scope: dialogue, + trace, every harness   o newest / best first"),
    ("Memories", "Enter: memories of the namespace, newest first (more load at the end)   i import a file (selected namespace, or documents)"),
    ("Detail", "SHA-256 of the text, its source and session file, each recomputed and checked   j k PgUp PgDn scroll   d delete"),
    ("Embedding", "b rebuild the word-vector table (background)   u embed memories without a vector   p record a port file"),
    ("Store", "P pause or resume logging for the selected harness   V verify: recompute every SHA-256 (background)"),
    ("Backup", "B local backup (VACUUM INTO, 600)   V verify backup   M merge from backup   X export session   CLI: xksm backup --github"),
    ("Data", "everything stays on this machine; deletes are secure deletes; exports and backups are created mode 600"),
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
        let used = scr.text(i.x, y, &format!("{name:<11}"), 11.min(i.w), Style::fg(CYAN).bold());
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
    if a.detail.is_some() {
        match k {
            Key::Esc | Key::Char('q') => a.detail = None,
            Key::Down | Key::Char('j') => a.detail_scroll = a.detail_scroll.saturating_add(1),
            Key::Up | Key::Char('k') => a.detail_scroll = a.detail_scroll.saturating_sub(1),
            Key::PgDn => a.detail_scroll = a.detail_scroll.saturating_add(20),
            Key::PgUp => a.detail_scroll = a.detail_scroll.saturating_sub(20),
            Key::Home => a.detail_scroll = 0,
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
        Key::Char(ch @ '1'..='6') => a.tab = TABS[(ch as u8 - b'1') as usize],
        Key::Char('r') => {
            a.sync(true);
            a.status = "reloaded".into();
        }
        Key::Char('a') => {
            a.live = !a.live;
            a.status = format!(
                "live updates {}",
                if a.live { "on (the store is polled every 200 ms)" } else { "off (r reloads)" }
            );
        }
        Key::Char('n') => {
            a.start_input(Input::Note, String::new());
        }
        Key::Char('h') if a.tab != Tab::Store && a.tab != Tab::Backup => {
            a.harness_ix = (a.harness_ix + 1) % (a.harnesses.len() + 1);
            a.reload_sessions();
            a.clear_turns();
            a.load_turns(true);
            a.status = format!("harness: {}", a.current_harness().unwrap_or("all"));
        }
        _ => match a.tab {
            Tab::Sessions => sessions_key(a, k),
            Tab::Search => search_key(a, k),
            Tab::Memories => memories_key(a, k),
            Tab::Embedding => embedding_key(a, k),
            Tab::Store => store_key(a, k),
            Tab::Backup => backup_key(a, k),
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
            let path = expand(v.trim());
            if path.is_empty() {
                a.status = "merge: empty path".into();
                return;
            }
            match a.st.merge_from(&path) {
                Ok((added, skipped)) => {
                    a.status = format!("merged {path}: {added} added, {skipped} duplicates skipped");
                    a.reload_sessions();
                    a.reload_ns();
                    a.reload_snap();
                    a.load_turns(true);
                    a.load_mems(true);
                }
                Err(e) => a.status = format!("merge {path}: {e}"),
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
            a.load_turns(true); /* the preview follows the selection */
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

fn search_key(a: &mut App, k: Key) {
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
            /* reaching the end loads the next page */
            if a.mem_state.selected().is_some_and(|i| i + 1 >= a.mems.len()) && !a.mems_done {
                a.load_mems(false);
            }
        } else {
            move_sel(&mut a.ns_state, len_n, d);
            a.clear_mems();
            a.load_mems(true); /* the preview follows the selection */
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

fn embedding_key(a: &mut App, k: Key) {
    match k {
        Key::Char('b') => {
            a.trigger_build();
        }
        Key::Char('u') => {
            a.embed_new("embedding pass".into());
            a.reload_ns();
            a.reload_snap();
        }
        Key::Char('p') => {
            let p = a.st.port();
            a.start_input(Input::Port, p);
        }
        _ => {}
    }
}

fn store_key(a: &mut App, k: Key) {
    let len = a.harnesses.len();
    if let Some(d) = step_of(k) {
        move_sel(&mut a.harness_state, len, d);
        return;
    }
    if let Key::Char('V') | Key::Char('v') = k {
        a.trigger_verify_store();
        return;
    }
    if let Key::Char('P') | Key::Char('p') = k {
        if let Some(h) = a.harness_state.selected().and_then(|i| a.harnesses.get(i)).cloned() {
            let on = !a.st.paused(&h);
            a.status = match a.st.set_paused(&h, on) {
                Ok(()) => format!("{h}: logging {}", if on { "paused" } else { "active" }),
                Err(e) => format!("pause: {e}"),
            };
            a.reload_snap();
        }
    }
}

fn backup_key(a: &mut App, k: Key) {
    let len = a.backups.len();
    if let Some(d) = step_of(k) {
        move_sel(&mut a.backup_state, len, d);
        return;
    }
    match k {
        Key::Char('B') | Key::Char('b') => a.trigger_backup(),
        Key::Char('V') | Key::Char('v') => a.trigger_verify_backup(),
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

/// a key name of a script line: one character, or Enter Esc Tab BackTab Backspace Delete Up
/// Down Left Right PgUp PgDn Home End CtrlC CtrlU CtrlW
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

/// headless run of a key script (tests, reproducible bug reports): every line is a key name,
/// `Text:...` (typed characters), `Bytes:HEX` (raw terminal input through the decoder),
/// `Sync` (one live-update poll, as the interactive loop makes every 200 ms), `Exec:CMD`
/// (sh -c CMD, e.g. another process writing to the store), `Snap:NAME` (the screen to
/// DIR/NAME.txt) or a comment (#). Durations print as # so snapshots are exact.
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
        "usage: xksm-tui [STORE]   (default: $XKSM_STORE, else ~/XKS-memories/.index/agents.xksm); press ? inside for keys\n       \
         xksm-tui --version | -V\n       \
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
    let (mut path, mut script, mut snapdir, mut size) = (None, None, None, (200u16, 50u16));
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
            "--script" | "--snapshot" | "--size" => {
                let Some(v) = val else {
                    eprintln!("xksm-tui: {a} needs a value");
                    std::process::exit(2);
                };
                match a {
                    "--script" => script = Some(v),
                    "--snapshot" => snapdir = Some(v),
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
    let path = path.unwrap_or_else(default_store);
    ensure_store_parent(&path);
    let st = match Store::open(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("xksm-tui: {e}");
            std::process::exit(1);
        }
    };
    let mut app = App::new(st);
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
            dirty = true; /* an agent, a note or another process changed the store */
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
            /* clean exit on stdin EOF / POLLHUP (never busy-spin) */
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
        /* U+00A0 (NBSP, 2 bytes) and U+3000 (ideographic space, 3 bytes) must not panic */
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

        /* mid-string deletion preserves suffix */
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
        /* top and bottom box borders must remain intact inside 80x20 */
        assert!(lines[1].contains('┌') && lines[1].contains('┐'), "top border damaged: {:?}", lines[1]);
        assert!(lines[18].contains('└') && lines[18].contains('┘'), "bottom border damaged: {:?}", lines[18]);
    }
}
