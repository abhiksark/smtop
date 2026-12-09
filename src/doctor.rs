// src/doctor.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The `smtop doctor` node report.

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Access to the node, so the report can be tested without one.
pub trait Probe {
    /// Ok(stdout) or Err(reason).
    ///
    /// The reason is one of `<program> not found`; `exit <code>: <line>`, with the
    /// first non-empty line of stderr, else of stdout; `exit <code>` when both are
    /// empty; `timed out after <n> s`; or `timed out after <n> s (process did not
    /// exit)` when the killed process is stuck.
    ///
    /// # Errors
    ///
    /// Returns the reason the program did not produce output.
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> Result<String, String>;

    /// Reads a file to a string.
    ///
    /// # Errors
    ///
    /// Returns the I/O error from reading `path`.
    fn read(&self, path: &Path) -> io::Result<String>;

    /// Entry names, sorted.
    ///
    /// # Errors
    ///
    /// Returns the I/O error from listing `dir`.
    fn list(&self, dir: &Path) -> io::Result<Vec<String>>;

    /// HTTP/1.0 GET; Ok(body).
    ///
    /// # Errors
    ///
    /// Returns the reason the request failed.
    fn http_get(&self, addr: &str, path: &str, timeout: Duration) -> Result<String, String>;

    /// Checks smtop's own DCGM FFI bindings against the running host engine.
    ///
    /// # Errors
    ///
    /// Returns the reason the bindings check failed.
    fn dcgm_bindings(&self) -> Result<String, String> {
        Err("not available".into())
    }
}

/// The `dcgmi dmon` field groups the report samples (DCGM 4.5.2 field IDs, as
/// `dcgmi dmon -l` lists them).
pub const DMON_GROUPS: [&str; 6] = [
    "1001,1002,1003,1004,1005,1006,1007,1008",
    "1009,1010,1011,1012,1013,1014,1015,1016",
    "1040,1041,1042,1043,1044,1045,1046,1047",
    "100,113,114,112,150,140,155,164",
    "203,250,252,230,311,310,392,393",
    "395,237,238,202,400,401,402,403",
];

const SHORT: Duration = Duration::from_secs(10);
const DMON: Duration = Duration::from_secs(20);
const EXPORTER: Duration = Duration::from_secs(5);
const EXPORTER_ADDR: &str = "127.0.0.1:9400";
const MAX_ANCESTRY_STEPS: usize = 32;
const LDCONFIG: [&str; 3] = ["ldconfig", "/sbin/ldconfig", "/usr/sbin/ldconfig"];

/// The real node: spawns programs, reads files, opens sockets.
pub struct System;

impl Probe for System {
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> Result<String, String> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| match e.kind() {
                io::ErrorKind::NotFound => not_found(program),
                _ => e.to_string(),
            })?;
        let stdout = drain(child.stdout.take());
        let stderr = drain(child.stderr.take());
        let status = match wait_for(|| child.try_wait(), timeout) {
            Ok(Some(status)) => status,
            Ok(None) => {
                // Best effort: the child may already be gone.
                let _ = child.kill();
                return Err(after_kill(timeout, KILL_GRACE, || child.try_wait()));
            }
            Err(e) => {
                // Best effort: do not leave a child running that can no longer be watched.
                let _ = child.kill();
                return Err(e.to_string());
            }
        };
        // A grandchild can keep the pipes open; do not wait on it for long.
        let stdout = stdout.recv_timeout(DRAIN_GRACE).unwrap_or_default();
        let stderr = stderr.recv_timeout(DRAIN_GRACE).unwrap_or_default();
        if status.success() {
            Ok(stdout)
        } else {
            let code = status
                .code()
                .map_or_else(|| "signal".to_owned(), |c| c.to_string());
            Err(exit_reason(&code, &stdout, &stderr))
        }
    }

    fn read(&self, path: &Path) -> io::Result<String> {
        // /proc/<pid>/cmdline is not always valid UTF-8, so decode lossily.
        std::fs::read(path).map(|b| String::from_utf8_lossy(&b).into_owned())
    }

    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        let mut names = std::fs::read_dir(dir)?
            .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
            .collect::<io::Result<Vec<_>>>()?;
        names.sort();
        Ok(names)
    }

    fn http_get(&self, addr: &str, path: &str, timeout: Duration) -> Result<String, String> {
        let sock = addr
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or_else(|| "no address".to_owned())?;
        let mut stream = TcpStream::connect_timeout(&sock, timeout).map_err(|e| e.to_string())?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        let request = format!("GET {path} HTTP/1.0\r\nHost: localhost\r\n\r\n");
        stream
            .write_all(request.as_bytes())
            .map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&raw);
        let (head, body) = text.split_once("\r\n\r\n").ok_or("malformed response")?;
        let status = head.lines().next().unwrap_or("");
        if status.split_whitespace().nth(1) == Some("200") {
            Ok(body.to_owned())
        } else {
            Err(format!("HTTP status: {status}"))
        }
    }

    fn dcgm_bindings(&self) -> Result<String, String> {
        crate::source::dcgm::check()
    }
}

const POLL: Duration = Duration::from_millis(50);
const DRAIN_GRACE: Duration = Duration::from_secs(1);

const KILL_GRACE: Duration = Duration::from_secs(2);

/// The reason [`Probe::run`] gives when `program` cannot be started.
fn not_found(program: &str) -> String {
    format!("{program} not found")
}

/// Polls `poll` until it returns an exit status, or `limit` passes (`Ok(None)`).
fn wait_for(
    mut poll: impl FnMut() -> io::Result<Option<ExitStatus>>,
    limit: Duration,
) -> io::Result<Option<ExitStatus>> {
    let deadline = Instant::now() + limit;
    loop {
        if let Some(status) = poll()? {
            return Ok(Some(status));
        }
        if Instant::now() >= deadline {
            return Ok(None);
        }
        thread::sleep(POLL);
    }
}

/// The reason for a child killed at its `timeout`, after polling it for at most `grace`.
///
/// A child in uninterruptible sleep (nvidia-smi on a GPU that fell off the bus)
/// does not die on SIGKILL until its system call returns, so it is left behind
/// unreaped rather than waited on without a limit.
fn after_kill(
    timeout: Duration,
    grace: Duration,
    poll: impl FnMut() -> io::Result<Option<ExitStatus>>,
) -> String {
    let reason = format!("timed out after {} s", timeout.as_secs());
    match wait_for(poll, grace) {
        Ok(Some(_)) => reason,
        Ok(None) | Err(_) => format!("{reason} (process did not exit)"),
    }
}

/// `exit <code>: <line>` with the first non-empty line of `stderr`, else of
/// `stdout` (dcgmi and nvidia-smi print their errors there), or `exit <code>`.
fn exit_reason(code: &str, stdout: &str, stderr: &str) -> String {
    fn first(text: &str) -> Option<&str> {
        text.lines().map(str::trim).find(|l| !l.is_empty())
    }
    match first(stderr).or_else(|| first(stdout)) {
        Some(line) => format!("exit {code}: {line}"),
        None => format!("exit {code}"),
    }
}

/// Reads `pipe` to the end on a thread; the text arrives on the returned channel.
fn drain<R: Read + Send + 'static>(pipe: Option<R>) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut pipe) = pipe {
            // A read error leaves whatever was read so far.
            let _ = pipe.read_to_end(&mut buf);
        }
        // The receiver may have given up on a timeout.
        let _ = tx.send(String::from_utf8_lossy(&buf).into_owned());
    });
    rx
}

/// The parent pid from the contents of `/proc/<pid>/stat`.
///
/// The command name sits in parentheses and may itself contain spaces and
/// parentheses, so the fields are counted from the last `)`.
pub(crate) fn parse_ppid(stat: &str) -> Option<u32> {
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_whitespace().nth(1)?.parse().ok()
}

/// Builds the whole report. Never fails: a probe that fails is written into its section.
#[must_use]
pub fn report(p: &dyn Probe) -> String {
    let mut out = Vec::new();
    // Writing to a Vec cannot fail.
    let _ = write_report(p, &mut out);
    String::from_utf8_lossy(&out).into_owned()
}

/// Writes the report to `out`, flushing each section as soon as it is complete,
/// so a slow probe shows progress and an interrupted run keeps what was printed.
///
/// A probe that fails is written into its section.
///
/// # Errors
///
/// Returns the first error from writing to `out`; the report stops there.
pub fn write_report(p: &dyn Probe, out: &mut dyn Write) -> io::Result<()> {
    writeln!(
        out,
        "smtop doctor {}\nnote: this report lists GPU processes' command lines; remove anything private before sharing it.",
        env!("CARGO_PKG_VERSION")
    )?;
    out.flush()?;
    section(out, "system", Ok(system(p)))?;
    section(out, "libdcgm", libdcgm(p))?;
    let smi = |args: &[&str]| p.run("nvidia-smi", args, SHORT);
    section(out, "dcgm", p.run("dcgmi", &["-v"], SHORT))?;
    section(
        out,
        "gpus",
        smi(&[
            "--query-gpu=index,name,uuid,pci.bus_id,driver_version,mig.mode.current",
            "--format=csv",
        ]),
    )?;
    section(out, "topology", smi(&["topo", "-m"]))?;
    section(out, "nvlink", smi(&["nvlink", "-s"]))?;
    let profile = p.run("dcgmi", &["profile", "-l"], SHORT);
    // `dcgmi profile -l` is the host engine probe: when it fails, every field
    // call would fail the same way, one slow call at a time. When it hangs,
    // so would each group call, at 20 s apiece.
    let engine_up = profile.is_ok();
    let engine_hung = profile
        .as_ref()
        .is_err_and(|reason| reason.starts_with("timed out"));
    section(out, "profiling groups", profile)?;
    let bindings = if engine_hung {
        Err("not sampled: dcgmi profile -l timed out".to_owned())
    } else {
        p.dcgm_bindings()
    };
    section(out, "dcgm bindings", bindings)?;
    for ids in DMON_GROUPS {
        let result = if engine_hung {
            Err("not sampled: dcgmi profile -l timed out".to_owned())
        } else {
            dmon(p, ids, engine_up)
        };
        section(out, &format!("dmon {ids}"), result)?;
    }
    section(out, "infiniband", Ok(infiniband(p)))?;
    section(out, "gpu processes", gpu_processes(p))?;
    match p.http_get(EXPORTER_ADDR, "/metrics", EXPORTER) {
        Ok(body) => {
            let n = body
                .lines()
                .filter(|l| l.starts_with("DCGM_FI_PROF_"))
                .count();
            writeln!(
                out,
                "== dcgm-exporter ==\nDCGM_FI_PROF_ metrics served: {n}"
            )?;
        }
        Err(e) => writeln!(out, "== dcgm-exporter ==\nnot reachable: {e}")?,
    }
    out.flush()
}

/// Writes `== title ==` and the result (or `(failed: reason)`) to `out`, then flushes it.
fn section(out: &mut dyn Write, title: &str, result: Result<String, String>) -> io::Result<()> {
    let body = match result {
        Ok(text) => strip_ansi(&text).trim_end().to_owned(),
        Err(reason) => format!("(failed: {reason})"),
    };
    write!(out, "== {title} ==\n{body}\n\n")?;
    out.flush()
}

/// Samples one dmon group. When the group is rejected (one unsupported field
/// fails the whole call), retries each field alone to show which ones work.
///
/// There is no retry when `engine_up` is false or the group call shows that
/// dcgmi is missing or hung: each field call would fail the same way.
fn dmon(p: &dyn Probe, ids: &str, engine_up: bool) -> Result<String, String> {
    let reason = match p.run("dcgmi", &["dmon", "-e", ids, "-c", "3"], DMON) {
        Ok(text) => return Ok(text),
        Err(reason) => reason,
    };
    if !engine_up || reason == not_found("dcgmi") || reason.starts_with("timed out") {
        return Err(reason);
    }
    let mut lines = vec![format!("(group failed: {reason}; trying each field)")];
    for id in ids.split(',') {
        match p.run("dcgmi", &["dmon", "-e", id, "-c", "1"], SHORT) {
            Ok(text) => {
                let last = text.lines().rev().map(str::trim).find(|l| !l.is_empty());
                lines.push(format!("{id}: {}", last.unwrap_or("")));
            }
            Err(reason) => {
                lines.push(format!("{id}: not supported ({reason})"));
                if reason.starts_with("timed out") {
                    lines.push("(stopping: a field timed out)".to_owned());
                    break;
                }
            }
        }
    }
    Ok(lines.join("\n"))
}

/// Removes `ESC [ ... <letter>` sequences, which `nvidia-smi topo` uses to underline its header.
fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            // Skip the CSI sequence up to and including its final letter.
            for n in chars.by_ref() {
                if n.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn system(p: &dyn Probe) -> String {
    let os = p
        .read(Path::new("/etc/os-release"))
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("PRETTY_NAME="))
                .map(|v| v.trim().trim_matches('"').to_owned())
        })
        .unwrap_or_else(|| "?".into());
    let kernel = p
        .read(Path::new("/proc/sys/kernel/osrelease"))
        .map_or_else(|_| "?".into(), |s| s.trim().to_owned());
    let glibc = p
        .run("getconf", &["GNU_LIBC_VERSION"], SHORT)
        .map_or_else(|_| "?".into(), |s| s.trim().to_owned());
    format!("os: {os}\nkernel: {kernel}\nglibc: {glibc}")
}

/// Runs `ldconfig -p` from `PATH`, then from where it usually lives: a non-root
/// `PATH` on Debian has no sbin directory.
fn ldconfig_cache(p: &dyn Probe) -> Result<String, String> {
    for program in LDCONFIG {
        match p.run(program, &["-p"], SHORT) {
            Err(reason) if reason == not_found(program) => {}
            result => return result,
        }
    }
    Err(not_found("ldconfig"))
}

fn libdcgm(p: &dyn Probe) -> Result<String, String> {
    let cache = ldconfig_cache(p)?;
    let lines: Vec<&str> = cache
        .lines()
        .filter(|l| l.contains("libdcgm.so"))
        .map(str::trim)
        .collect();
    Ok(if lines.is_empty() {
        "libdcgm.so.4 not found".to_owned()
    } else {
        lines.join("\n")
    })
}

fn infiniband(p: &dyn Probe) -> String {
    let root = Path::new("/sys/class/infiniband");
    let mut lines = Vec::new();
    for dev in p.list(root).unwrap_or_default() {
        let ports = root.join(&dev).join("ports");
        for port in p.list(&ports).unwrap_or_default() {
            let attr = |name: &str| {
                p.read(&ports.join(&port).join(name))
                    .map_or_else(|_| "?".into(), |s| s.trim().to_owned())
            };
            lines.push(format!(
                "{dev} port {port}: {}, {}, {}",
                attr("state"),
                attr("rate"),
                attr("link_layer")
            ));
        }
    }
    if lines.is_empty() {
        "none".into()
    } else {
        lines.join("\n")
    }
}

fn gpu_processes(p: &dyn Probe) -> Result<String, String> {
    let csv = p.run(
        "nvidia-smi",
        &[
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader",
        ],
        SHORT,
    )?;
    let lines: Vec<String> = csv
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            match f.as_slice() {
                [pid, uuid, mem] => match pid.parse::<u32>() {
                    Ok(n) => format!("{pid} {uuid} {mem}: {}", ancestry(p, n)),
                    Err(_) => line.trim().to_owned(),
                },
                _ => line.trim().to_owned(),
            }
        })
        .collect();
    Ok(if lines.is_empty() {
        "none".into()
    } else {
        lines.join("\n")
    })
}

/// `cmdline <- parent cmdline <- ...` for `pid`, ending at pid 0 or 1, after
/// 32 steps, or at the first step that cannot be read (shown as `?`).
fn ancestry(p: &dyn Probe, start: u32) -> String {
    let mut chain = Vec::new();
    let mut cur = start;
    for _ in 0..MAX_ANCESTRY_STEPS {
        let cmdline = p
            .read(Path::new(&format!("/proc/{cur}/cmdline")))
            .map(|s| s.trim_end_matches('\0').replace('\0', " "))
            .ok()
            .filter(|s| !s.is_empty());
        let Some(cmdline) = cmdline else {
            chain.push("?".to_owned());
            break;
        };
        chain.push(cmdline);
        let parent = p
            .read(Path::new(&format!("/proc/{cur}/stat")))
            .ok()
            .and_then(|s| parse_ppid(&s));
        match parent {
            Some(0 | 1) => break,
            Some(next) => cur = next,
            None => {
                chain.push("?".to_owned());
                break;
            }
        }
    }
    chain.join(" <- ")
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;

    use super::*;

    /// Canned answers keyed by `"<program> <args>"`, path, or `"<addr><path>"`.
    #[derive(Default)]
    struct FakeProbe {
        cmds: HashMap<String, Result<String, String>>,
        files: HashMap<PathBuf, String>,
        dirs: HashMap<PathBuf, Vec<String>>,
        http: HashMap<String, Result<String, String>>,
        bindings: Option<Result<String, String>>,
        bindings_calls: std::cell::Cell<usize>,
        calls: std::cell::RefCell<Vec<String>>,
    }

    const GPU_QUERY: &str =
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader";

    impl FakeProbe {
        fn empty() -> Self {
            Self::default()
        }

        fn cmd(mut self, key: &str, out: &str) -> Self {
            self.cmds.insert(key.into(), Ok(out.into()));
            self
        }

        fn cmd_err(mut self, key: &str, reason: &str) -> Self {
            self.cmds.insert(key.into(), Err(reason.into()));
            self
        }

        fn file(mut self, path: &str, body: &str) -> Self {
            self.files.insert(path.into(), body.into());
            self
        }

        fn dir(mut self, path: &str, names: &[&str]) -> Self {
            let names = names.iter().map(|n| (*n).to_owned()).collect();
            self.dirs.insert(path.into(), names);
            self
        }

        fn exporter(self, body: &str) -> Self {
            let mut p = self;
            p.http
                .insert("127.0.0.1:9400/metrics".into(), Ok(body.into()));
            p
        }

        fn bindings(mut self, result: Result<&str, &str>) -> Self {
            self.bindings = Some(result.map(str::to_owned).map_err(str::to_owned));
            self
        }

        fn proc(self, pid: u32, parent: u32, cmdline: Option<&str>) -> Self {
            let mut p = self.file(
                &format!("/proc/{pid}/stat"),
                &format!("{pid} (x y) S {parent} 1 1 0"),
            );
            if let Some(c) = cmdline {
                p = p.file(&format!("/proc/{pid}/cmdline"), c);
            }
            p
        }

        fn with_exporter(body: &str) -> Self {
            Self::empty().exporter(body)
        }

        fn with_gpu_process(pid: u32, parent: u32, parent_cmdline: Option<&str>) -> Self {
            let mut p = Self::empty()
                .cmd(GPU_QUERY, &format!("{pid}, GPU-aaaa, 1000 MiB\n"))
                .proc(pid, parent, Some("python\0train.py\0"));
            if let Some(c) = parent_cmdline {
                p = p.proc(parent, 1, Some(c));
            }
            p
        }

        fn healthy_node() -> Self {
            let mut p = Self::with_gpu_process(300, 200, Some("bash\0"))
                .file("/etc/os-release", "NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n")
                .file("/proc/sys/kernel/osrelease", "6.8.0\n")
                .cmd("getconf GNU_LIBC_VERSION", "glibc 2.39\n")
                .cmd("ldconfig -p", "\tlibdcgm.so.4 (libc6,x86-64) => /usr/lib/libdcgm.so.4\n\tlibc.so.6 => x\n")
                .cmd("dcgmi -v", "version: 4.5.2\n")
                .cmd("nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,mig.mode.current --format=csv", "0, A6000\n")
                .cmd("nvidia-smi topo -m", "GPU0 X\n")
                .cmd("nvidia-smi nvlink -s", "none\n")
                .cmd("dcgmi profile -l", "groups\n")
                .bindings(Ok(
                    "smtop's DCGM 4.5.2 bindings: libdcgm 4.5.2, host engine 4.5.2; 1 GPUs\n\
                     GPU 0: A6000, gpu_util 0, sm_active 0.000",
                ))
                .dir("/sys/class/infiniband", &["mlx5_0"])
                .dir("/sys/class/infiniband/mlx5_0/ports", &["1"])
                .file("/sys/class/infiniband/mlx5_0/ports/1/state", "4: ACTIVE\n")
                .file("/sys/class/infiniband/mlx5_0/ports/1/rate", "200 Gb/sec (4X HDR)\n")
                .exporter("DCGM_FI_PROF_SM_ACTIVE{gpu=\"0\"} 0.5\n");
            for g in DMON_GROUPS {
                p = p.cmd(&format!("dcgmi dmon -e {g} -c 3"), "# Entity\n");
            }
            p
        }
    }

    impl Probe for FakeProbe {
        fn run(&self, program: &str, args: &[&str], _: Duration) -> Result<String, String> {
            let key = std::iter::once(program)
                .chain(args.iter().copied())
                .collect::<Vec<_>>()
                .join(" ");
            self.calls.borrow_mut().push(key.clone());
            self.cmds
                .get(&key)
                .cloned()
                .unwrap_or_else(|| Err(not_found(program)))
        }
        fn read(&self, path: &Path) -> io::Result<String> {
            self.files
                .get(path)
                .cloned()
                .ok_or_else(|| io::ErrorKind::NotFound.into())
        }
        fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
            self.dirs
                .get(dir)
                .cloned()
                .ok_or_else(|| io::ErrorKind::NotFound.into())
        }
        fn http_get(&self, addr: &str, path: &str, _: Duration) -> Result<String, String> {
            self.http
                .get(&format!("{addr}{path}"))
                .cloned()
                .unwrap_or_else(|| Err("connection refused".into()))
        }
        fn dcgm_bindings(&self) -> Result<String, String> {
            self.bindings_calls.set(self.bindings_calls.get() + 1);
            self.bindings
                .clone()
                .unwrap_or_else(|| Err(crate::source::SourceError::DcgmMissing.to_string()))
        }
    }

    #[test]
    fn report_lists_sections_in_order() {
        let r = report(&FakeProbe::healthy_node());
        let titles: Vec<&str> = r.lines().filter(|l| l.starts_with("== ")).collect();
        assert_eq!(titles.len(), 17);
        assert_eq!(titles[0], "== system ==");
        assert_eq!(titles[7], "== dcgm bindings ==");
        assert_eq!(
            titles[8],
            "== dmon 1001,1002,1003,1004,1005,1006,1007,1008 =="
        );
        assert_eq!(titles[16], "== dcgm-exporter ==");
        assert!(r.starts_with(&format!("smtop doctor {}", env!("CARGO_PKG_VERSION"))));
        assert_eq!(
            r.lines().nth(1).unwrap(),
            "note: this report lists GPU processes' command lines; remove anything private before sharing it."
        );
    }

    #[test]
    fn report_renders_healthy_node() {
        let r = report(&FakeProbe::healthy_node());
        assert!(
            r.contains("== system ==\nos: Ubuntu 24.04 LTS\nkernel: 6.8.0\nglibc: glibc 2.39\n")
        );
        assert!(
            r.contains("== libdcgm ==\n\tlibdcgm.so.4")
                || r.contains("== libdcgm ==\nlibdcgm.so.4")
        );
        assert!(!r.contains("libc.so.6"));
        assert!(r.contains("mlx5_0 port 1: 4: ACTIVE, 200 Gb/sec (4X HDR), ?"));
        assert!(r.contains("300 GPU-aaaa 1000 MiB: python train.py <- bash\n"));
        assert!(r.contains("DCGM_FI_PROF_ metrics served: 1"));
        assert!(!r.contains("(failed"));
    }

    #[test]
    fn report_survives_missing_tools() {
        let p = FakeProbe::empty();
        let r = report(&p);
        // libdcgm; dcgm, profiling groups and the six dmon groups; gpus, topology,
        // nvlink and gpu processes
        assert_eq!(r.matches("(failed: ldconfig not found)").count(), 1);
        assert_eq!(r.matches("(failed: dcgmi not found)").count(), 8);
        assert_eq!(r.matches("(failed: nvidia-smi not found)").count(), 4);
        assert_eq!(r.matches(" not found)\n").count(), 13);
        assert!(!r.contains(": not supported ("));
        assert!(!p.calls.borrow().iter().any(|c| c.ends_with("-c 1")));
        assert!(r.contains("== system ==\nos: ?\nkernel: ?\nglibc: ?"));
        assert!(r.contains("== infiniband ==\nnone"));
        assert!(r.contains("not reachable"));
    }

    #[test]
    fn libdcgm_absent_from_cache() {
        let p = FakeProbe::empty().cmd("ldconfig -p", "\tlibc.so.6 => x\n");
        assert!(report(&p).contains("== libdcgm ==\nlibdcgm.so.4 not found\n"));
    }

    #[test]
    fn libdcgm_tries_sbin_when_ldconfig_is_not_on_path() {
        let p = FakeProbe::empty().cmd(
            "/sbin/ldconfig -p",
            "\tlibdcgm.so.4 (libc6,x86-64) => /usr/lib/libdcgm.so.4\n",
        );
        let r = report(&p);
        assert!(
            r.contains("== libdcgm ==\nlibdcgm.so.4 (libc6,x86-64) => /usr/lib/libdcgm.so.4\n")
        );
        let calls = p.calls.borrow();
        let tried: Vec<&String> = calls.iter().filter(|c| c.contains("ldconfig")).collect();
        assert_eq!(tried, ["ldconfig -p", "/sbin/ldconfig -p"]);
    }

    #[test]
    fn libdcgm_tries_every_ldconfig_location() {
        let p = FakeProbe::empty();
        let _ = report(&p);
        let calls = p.calls.borrow();
        let tried: Vec<&String> = calls.iter().filter(|c| c.contains("ldconfig")).collect();
        assert_eq!(
            tried,
            ["ldconfig -p", "/sbin/ldconfig -p", "/usr/sbin/ldconfig -p"]
        );
    }

    #[test]
    fn libdcgm_reports_a_failing_ldconfig_without_fallback() {
        let p = FakeProbe::empty().cmd_err("ldconfig -p", "exit 1: boom");
        assert!(report(&p).contains("== libdcgm ==\n(failed: exit 1: boom)\n"));
        assert!(
            !p.calls
                .borrow()
                .iter()
                .any(|c| c.contains("/sbin/ldconfig"))
        );
    }

    #[test]
    fn ancestry_handles_vanished_parent() {
        // pid 300 -> ppid 200 whose /proc entry is missing
        let r = report(&FakeProbe::with_gpu_process(300, 200, None));
        assert!(r.contains("300 GPU-aaaa 1000 MiB: python train.py <- ?"));
    }

    #[test]
    fn ancestry_handles_unreadable_stat() {
        let p = FakeProbe::empty()
            .cmd(GPU_QUERY, "300, GPU-aaaa, 1000 MiB\n")
            .file("/proc/300/cmdline", "python\0");
        assert!(report(&p).contains("300 GPU-aaaa 1000 MiB: python <- ?\n"));
    }

    #[test]
    fn ancestry_stops_at_init_and_caps_steps() {
        let mut p = FakeProbe::empty().cmd(GPU_QUERY, "1000, GPU-aaaa, 1 MiB\n");
        for pid in 1000..1100 {
            p = p.proc(pid, pid + 1, Some("loop\0"));
        }
        let r = report(&p);
        let line = r.lines().find(|l| l.starts_with("1000 GPU-aaaa")).unwrap();
        assert_eq!(line.matches("loop").count(), 32);
        let p = FakeProbe::empty()
            .cmd(GPU_QUERY, "5, GPU-aaaa, 1 MiB\n")
            .proc(5, 1, Some("a\0"));
        assert!(report(&p).contains("5 GPU-aaaa 1 MiB: a\n"));
    }

    #[test]
    fn gpu_processes_none_and_malformed() {
        let p = FakeProbe::empty().cmd(GPU_QUERY, "");
        assert!(report(&p).contains("== gpu processes ==\nnone\n"));
        let p = FakeProbe::empty().cmd(GPU_QUERY, "garbage\n");
        assert!(report(&p).contains("== gpu processes ==\ngarbage\n"));
    }

    #[test]
    fn exporter_unreachable() {
        assert!(report(&FakeProbe::empty()).contains("== dcgm-exporter ==\nnot reachable: "));
    }

    #[test]
    fn exporter_counts_only_samples() {
        let body = "# HELP DCGM_FI_PROF_SM_ACTIVE x\n# TYPE DCGM_FI_PROF_SM_ACTIVE gauge\nDCGM_FI_PROF_SM_ACTIVE{gpu=\"0\"} 0.5\nDCGM_FI_DEV_GPU_TEMP{gpu=\"0\"} 40\n";
        assert!(
            report(&FakeProbe::with_exporter(body)).contains("DCGM_FI_PROF_ metrics served: 1")
        );
        assert!(report(&FakeProbe::with_exporter("garbage")).contains("metrics served: 0"));
    }

    #[test]
    fn infiniband_unreadable_files_show_question_marks() {
        let p = FakeProbe::empty()
            .dir("/sys/class/infiniband", &["mlx5_0"])
            .dir("/sys/class/infiniband/mlx5_0/ports", &["1"]);
        assert!(report(&p).contains("mlx5_0 port 1: ?, ?, ?"));
    }

    #[test]
    fn topology_loses_ansi_escapes() {
        let p = FakeProbe::empty().cmd("nvidia-smi topo -m", "\x1b[4mGPU0\x1b[0m\tX\n");
        let r = report(&p);
        assert!(r.contains("== topology ==\nGPU0\tX\n") && !r.contains('\x1b'));
    }

    const UNSUPPORTED: &str = "exit 250: Error setting watches. Result: -6: Feature not supported";

    /// `dcgmi profile -l` answers, so the host engine is up.
    fn engine_up() -> FakeProbe {
        FakeProbe::empty().cmd("dcgmi profile -l", "groups\n")
    }

    fn field_calls(p: &FakeProbe) -> usize {
        p.calls
            .borrow()
            .iter()
            .filter(|c| c.ends_with("-c 1"))
            .count()
    }

    #[test]
    fn failed_dmon_group_retries_each_field() {
        let group = DMON_GROUPS[0];
        let p = engine_up()
            .cmd_err(&format!("dcgmi dmon -e {group} -c 3"), UNSUPPORTED)
            .cmd_err("dcgmi dmon -e 1001 -c 1", UNSUPPORTED)
            .cmd(
                "dcgmi dmon -e 1002 -c 1",
                "#Entity SMACT\nID\nGPU 0 0.500\n\n",
            );
        let r = report(&p);
        assert!(r.contains(&format!(
            "== dmon {group} ==\n(group failed: {UNSUPPORTED}; trying each field)\n1001: not supported ({UNSUPPORTED})\n1002: GPU 0 0.500\n"
        )));
        assert!(r.contains("\n1008: not supported (dcgmi not found)\n"));
        assert_eq!(field_calls(&p), 8);
    }

    #[test]
    fn dmon_skips_field_retry_when_dcgmi_is_missing() {
        let p = engine_up();
        let r = report(&p);
        assert_eq!(field_calls(&p), 0);
        // dcgm (`dcgmi -v`) and the six dmon groups
        assert_eq!(r.matches("(failed: dcgmi not found)").count(), 7);
        assert!(!r.contains("trying each field"));
    }

    #[test]
    fn dmon_skips_field_retry_when_profile_list_failed() {
        let lost = "exit 235: Error: unable to establish a connection to the specified host engine";
        let mut p = FakeProbe::empty().cmd_err("dcgmi profile -l", lost);
        for g in DMON_GROUPS {
            p = p.cmd_err(&format!("dcgmi dmon -e {g} -c 3"), lost);
        }
        let r = report(&p);
        assert_eq!(field_calls(&p), 0);
        // profiling groups and the six dmon groups
        assert_eq!(r.matches(&format!("(failed: {lost})")).count(), 7);
        assert!(!r.contains("trying each field"));
    }

    #[test]
    fn dmon_groups_are_skipped_when_the_engine_hangs() {
        let p = FakeProbe::empty().cmd_err("dcgmi profile -l", "timed out after 10 s");
        let r = report(&p);
        assert!(!p.calls.borrow().iter().any(|c| c.starts_with("dcgmi dmon")));
        assert_eq!(
            r.matches("(failed: not sampled: dcgmi profile -l timed out)")
                .count(),
            7
        );
    }

    #[test]
    fn dmon_group_timeout_skips_field_retry() {
        let mut p = engine_up();
        for g in DMON_GROUPS {
            p = p.cmd_err(&format!("dcgmi dmon -e {g} -c 3"), "timed out after 20 s");
        }
        let r = report(&p);
        assert_eq!(field_calls(&p), 0);
        assert_eq!(r.matches("(failed: timed out after 20 s)").count(), 6);
        assert!(!r.contains("trying each field"));
    }

    #[test]
    fn dmon_field_timeout_stops_group() {
        let group = DMON_GROUPS[0];
        let p = engine_up()
            .cmd_err(&format!("dcgmi dmon -e {group} -c 3"), "exit 1: boom")
            .cmd_err("dcgmi dmon -e 1001 -c 1", "timed out after 10 s");
        let r = report(&p);
        let singles = |id: &str| {
            p.calls
                .borrow()
                .iter()
                .filter(|c| c.starts_with(&format!("dcgmi dmon -e {id} -c 1")))
                .count()
        };
        assert_eq!(singles("1001"), 1);
        assert_eq!(singles("1002"), 0);
        assert!(r.contains(
            "1001: not supported (timed out after 10 s)\n(stopping: a field timed out)\n"
        ));
    }

    /// Collects the text, and at each flush notes the probe calls made so far.
    struct Recorder<'a> {
        calls: &'a std::cell::RefCell<Vec<String>>,
        text: String,
        flushed: Vec<(usize, String)>,
    }

    impl Write for Recorder<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.text.push_str(&String::from_utf8_lossy(buf));
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            let made = self.calls.borrow().len();
            self.flushed.push((made, self.text.clone()));
            Ok(())
        }
    }

    #[test]
    fn report_streams_each_section() {
        let p = FakeProbe::healthy_node();
        let mut out = Recorder {
            calls: &p.calls,
            text: String::new(),
            flushed: Vec::new(),
        };
        write_report(&p, &mut out).unwrap();
        // The dcgm section is flushed before the dmon groups are sampled.
        let (made, _) = out
            .flushed
            .iter()
            .find(|(_, text)| text.contains("== dcgm =="))
            .unwrap();
        let calls = p.calls.borrow();
        assert!(!calls[..*made].iter().any(|c| c.starts_with("dcgmi dmon")));
        assert!(calls[*made..].iter().any(|c| c.starts_with("dcgmi dmon")));
        // The header and each of the 17 sections are flushed as they complete.
        assert_eq!(out.flushed.len(), 18);
        assert_eq!(out.text, report(&FakeProbe::healthy_node()));
    }

    struct BrokenPipe;

    impl Write for BrokenPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_report_stops_at_the_first_failed_write() {
        let p = FakeProbe::healthy_node();
        assert!(write_report(&p, &mut BrokenPipe).is_err());
        assert!(p.calls.borrow().is_empty());
    }

    #[test]
    fn stat_ppid_with_spaces_in_comm() {
        assert_eq!(parse_ppid("42 (my (odd) cmd) S 7 1 1 0"), Some(7));
        assert_eq!(parse_ppid("garbage"), None);
        assert_eq!(parse_ppid("42 (x) S notanumber"), None);
    }

    #[test]
    fn system_run_ok() {
        assert_eq!(
            System.run("echo", &["hi"], Duration::from_secs(5)).unwrap(),
            "hi\n"
        );
    }

    #[test]
    fn system_run_not_found() {
        assert_eq!(
            System
                .run("no-such-binary-x", &[], Duration::from_secs(5))
                .unwrap_err(),
            "no-such-binary-x not found"
        );
    }

    #[test]
    fn system_run_nonzero_exit() {
        let e = System
            .run(
                "sh",
                &["-c", "echo out; echo boom >&2; exit 3"],
                Duration::from_secs(5),
            )
            .unwrap_err();
        assert_eq!(e, "exit 3: boom");
    }

    #[test]
    fn system_run_reason_falls_back_to_stdout() {
        // dcgmi and nvidia-smi print their errors on stdout.
        let e = System
            .run("sh", &["-c", "echo boom; exit 3"], Duration::from_secs(5))
            .unwrap_err();
        assert_eq!(e, "exit 3: boom");
    }

    #[test]
    fn system_run_reason_skips_blank_lines() {
        let e = System
            .run(
                "sh",
                &["-c", "echo >&2; echo; echo '  boom  '; exit 3"],
                Duration::from_secs(5),
            )
            .unwrap_err();
        assert_eq!(e, "exit 3: boom");
    }

    #[test]
    fn system_run_reason_without_output() {
        let e = System
            .run("sh", &["-c", "exit 3"], Duration::from_secs(5))
            .unwrap_err();
        assert_eq!(e, "exit 3");
    }

    #[test]
    fn system_run_times_out() {
        let t = std::time::Instant::now();
        let e = System
            .run("sleep", &["5"], Duration::from_millis(200))
            .unwrap_err();
        assert_eq!(e, "timed out after 0 s");
        assert!(t.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn killed_child_that_does_not_exit_is_left_behind() {
        // A child in uninterruptible sleep ignores SIGKILL; the poll never sees it exit.
        let t = std::time::Instant::now();
        let reason = after_kill(Duration::from_secs(20), Duration::from_millis(100), || {
            Ok(None)
        });
        assert_eq!(reason, "timed out after 20 s (process did not exit)");
        assert!(t.elapsed() >= Duration::from_millis(100));
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn killed_child_whose_status_cannot_be_read_is_left_behind() {
        let reason = after_kill(Duration::from_secs(20), Duration::from_millis(100), || {
            Err(io::Error::other("no status"))
        });
        assert_eq!(reason, "timed out after 20 s (process did not exit)");
    }

    fn serve_once(response: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 512];
            // Read the whole request so closing does not reset the connection.
            let _ = s.read(&mut buf);
            s.write_all(response.as_bytes()).unwrap();
        });
        addr
    }

    #[test]
    fn system_http_get() {
        let addr = serve_once("HTTP/1.0 200 OK\r\n\r\nbody");
        let got = System.http_get(&addr, "/metrics", Duration::from_secs(5));
        assert_eq!(got, Ok("body".to_owned()));
    }

    #[test]
    fn system_http_get_rejects_bad_status_and_refusal() {
        let addr = serve_once("HTTP/1.0 500 Oops\r\n\r\nbody");
        let e = System
            .http_get(&addr, "/", Duration::from_secs(5))
            .unwrap_err();
        assert!(e.contains("500"));
        let addr = serve_once("nonsense");
        assert!(System.http_get(&addr, "/", Duration::from_secs(5)).is_err());
        let closed = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .to_string();
        assert!(
            System
                .http_get(&closed, "/", Duration::from_secs(5))
                .is_err()
        );
        assert!(
            System
                .http_get("not an address", "/", Duration::from_secs(1))
                .is_err()
        );
    }

    #[test]
    fn bindings_section_shows_the_check() {
        let p = engine_up().bindings(Ok("connected to host engine"));
        let r = report(&p);
        assert!(r.contains("== dcgm bindings ==\nconnected to host engine\n"));
        assert_eq!(p.bindings_calls.get(), 1);
    }

    #[test]
    fn bindings_failure_is_reported() {
        let p = engine_up().bindings(Err("boom"));
        let r = report(&p);
        assert!(r.contains("== dcgm bindings ==\n(failed: boom)\n"));
        assert_eq!(p.bindings_calls.get(), 1);
    }

    #[test]
    fn bindings_check_is_skipped_when_the_engine_hangs() {
        let p = FakeProbe::empty()
            .cmd_err("dcgmi profile -l", "timed out after 10 s")
            .bindings(Ok("should not run"));
        let r = report(&p);
        assert_eq!(p.bindings_calls.get(), 0);
        assert!(
            r.contains("== dcgm bindings ==\n(failed: not sampled: dcgmi profile -l timed out)\n")
        );
    }

    #[test]
    fn system_read_and_list() {
        assert!(System.read(Path::new("/proc/self/stat")).is_ok());
        assert!(
            System
                .list(Path::new("/proc/self"))
                .unwrap()
                .contains(&"stat".to_string())
        );
    }
}
