use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::UNIX_EPOCH;

use anyhow::{anyhow, Context, Result};
use ignore::WalkBuilder;

#[cfg(unix)]
use std::ffi::CString;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

const IGNORED_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__", "dist"];

pub const PROJECT_MEMORY_REL_PATH: &str = ".cinder/memory.md";
pub const PROJECT_MEMORY_TEMPLATE: &str = "# Project Memory\n\n## Architecture & Conventions\n- Describe key modules, patterns, and invariants here.\n\n## Key Commands\n- Test: \n- Build: \n\n## Notes for Local Assistant\n- Keep responses concise and preserve existing security checks.\n";
/// Maximum candidate files whose contents are read during `/suggest-files` and `@auto`.
pub const MAX_SUGGEST_CONTENT_READS: usize = 200;

#[derive(Debug, Clone)]
pub struct TreeEntry {
    pub rel_path: String,
    pub display_name: String,
    pub depth: usize,
    pub is_dir: bool,
    pub size_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct AttachedFile {
    pub rel_path: String,
    pub content: String,
    pub size_bytes: u64,
    pub approx_tokens: usize,
    pub mtime_secs: Option<u64>,
    pub content_hash: u64,
    pub is_virtual: bool,
}

#[derive(Debug, Clone)]
pub struct GrepHit {
    pub rel_path: String,
    pub line_number: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GitStatus {
    Clean,
    Dirty(usize),
    NotARepo,
}

#[derive(Debug, Clone)]
pub struct GitSummary {
    pub is_repo: bool,
    pub branch: String,
    pub status_lines: Vec<String>,
    pub staged_stat: String,
    pub unstaged_stat: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SecretFinding {
    pub kind: String,
    pub line_number: usize,
    pub preview: String,
}

#[derive(Debug, Clone, Default)]
pub struct ProjectMemoryState {
    pub loaded: bool,
    pub path: String,
    pub content: String,
    pub raw_bytes: usize,
    pub truncated: bool,
    pub redacted_count: usize,
    pub secret_findings: Vec<SecretFinding>,
    pub blocked_reason: Option<String>,
}

impl ProjectMemoryState {
    pub fn approx_tokens(&self) -> usize {
        if !self.loaded || self.content.is_empty() {
            0
        } else {
            (self.content.chars().count() as f64 / 4.0).ceil() as usize
        }
    }
}

#[derive(Debug, Clone)]
pub struct SuggestedFile {
    pub rel_path: String,
    pub score: u32,
    pub size_bytes: u64,
    pub approx_tokens: usize,
    pub reason: String,
    pub has_secrets: bool,
}

#[derive(Clone)]
pub struct Workspace {
    root: PathBuf,
    max_file_bytes: u64,
}

impl Workspace {
    pub fn from_cwd(max_file_kb: u64) -> Result<Self> {
        let cwd = std::env::current_dir().context("failed to read current working directory")?;
        Self::new(cwd, max_file_kb)
    }

    pub fn new(root: PathBuf, max_file_kb: u64) -> Result<Self> {
        let canonical = fs::canonicalize(&root)
            .with_context(|| format!("failed to canonicalize workspace root {}", root.display()))?;
        Ok(Self {
            root: canonical,
            max_file_bytes: max_file_kb.max(1) * 1024,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn max_file_bytes(&self) -> u64 {
        self.max_file_bytes
    }

    pub fn root_name(&self) -> String {
        self.root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace")
            .to_string()
    }

    pub fn relative_display(&self, full: &Path) -> String {
        full.strip_prefix(&self.root)
            .unwrap_or(full)
            .to_string_lossy()
            .replace('\\', "/")
    }

    /// Strict workspace jail: blocks traversal ('..'), absolute paths outside root,
    /// null bytes, and symlinks resolving outside the launch directory (CWD).
    pub fn resolve_jailed_path(&self, raw: &str, allow_missing: bool) -> Result<PathBuf> {
        let trimmed = raw.trim().trim_matches('`');
        if trimmed.is_empty() {
            return Err(anyhow!("Path cannot be empty."));
        }
        if trimmed.contains('\0') {
            return Err(anyhow!("Path contains invalid null byte."));
        }

        let input = Path::new(trimmed);
        let candidate = if input.is_absolute() {
            // Only accept absolute paths explicitly rooted inside the workspace.
            if !input.starts_with(&self.root) {
                return Err(anyhow!(
                    "Blocked path outside workspace jail: {}",
                    input.display()
                ));
            }
            input.to_path_buf()
        } else {
            for comp in input.components() {
                match comp {
                    Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                        return Err(anyhow!(
                            "Blocked path traversal outside workspace jail: {trimmed}"
                        ));
                    }
                    _ => {}
                }
            }
            self.root.join(input)
        };

        if candidate.exists() || fs::symlink_metadata(&candidate).is_ok() {
            let canonical = fs::canonicalize(&candidate).with_context(|| {
                format!("Failed to resolve path (broken symlink?): {trimmed}")
            })?;
            if !canonical.starts_with(&self.root) {
                return Err(anyhow!(
                    "Blocked symlink escape outside workspace jail: {trimmed} -> {}",
                    canonical.display()
                ));
            }
            return Ok(canonical);
        }

        if !allow_missing {
            return Err(anyhow!("File not found in workspace: {trimmed}"));
        }

        // For new files, verify the nearest existing ancestor stays jailed and
        // contains no symlink redirecting outside the workspace root.
        let mut cursor = candidate.as_path();
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        while !cursor.exists() && fs::symlink_metadata(cursor).is_err() {
            let Some(name) = cursor.file_name() else {
                return Err(anyhow!("Invalid target path: {trimmed}"));
            };
            tail.push(name.to_os_string());
            cursor = cursor
                .parent()
                .ok_or_else(|| anyhow!("Invalid parent path: {trimmed}"))?;
        }

        let canonical_ancestor = fs::canonicalize(cursor)
            .with_context(|| format!("Failed to canonicalize parent for {trimmed}"))?;
        if !canonical_ancestor.starts_with(&self.root) {
            return Err(anyhow!(
                "Blocked symlink parent escape outside workspace jail: {trimmed}"
            ));
        }

        let mut safe_target = canonical_ancestor;
        for part in tail.into_iter().rev() {
            safe_target.push(part);
        }
        if !safe_target.starts_with(&self.root) {
            return Err(anyhow!("Blocked path escaping workspace jail: {trimmed}"));
        }
        Ok(safe_target)
    }

    fn split_jailed_rel_components(&self, raw: &str) -> Result<(Vec<std::ffi::OsString>, String)> {
        let trimmed = raw.trim().trim_matches('`');
        if trimmed.is_empty() {
            return Err(anyhow!("Path cannot be empty."));
        }
        if trimmed.contains('\0') {
            return Err(anyhow!("Path contains invalid null byte."));
        }
        let input = Path::new(trimmed);
        let rel = if input.is_absolute() {
            input.strip_prefix(&self.root).map_err(|_| {
                anyhow!("Blocked path outside workspace jail: {}", input.display())
            })?
        } else {
            input
        };

        let mut parts: Vec<std::ffi::OsString> = Vec::new();
        let mut display_parts: Vec<String> = Vec::new();
        for comp in rel.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(seg) => {
                    parts.push(seg.to_os_string());
                    display_parts.push(seg.to_string_lossy().into_owned());
                }
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(anyhow!(
                        "Blocked path traversal outside workspace jail: {trimmed}"
                    ));
                }
            }
        }
        if parts.is_empty() {
            return Err(anyhow!("Path cannot resolve to workspace root directly: {trimmed}"));
        }
        Ok((parts, display_parts.join("/")))
    }

    #[cfg(unix)]
    fn open_parent_dirfd_jailed(
        &self,
        raw: &str,
        create_parents: bool,
    ) -> Result<(OwnedFd, CString, String)> {
        let (parts, rel_display) = self.split_jailed_rel_components(raw)?;
        let root_c = CString::new(self.root.as_os_str().as_bytes())
            .map_err(|_| anyhow!("Workspace root path contains null byte."))?;
        let root_raw = unsafe {
            libc::open(
                root_c.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if root_raw < 0 {
            return Err(std::io::Error::last_os_error()).with_context(|| {
                format!("Failed to open workspace root {}", self.root.display())
            });
        }
        let mut cur_fd = unsafe { OwnedFd::from_raw_fd(root_raw) };

        let (file_part, dir_parts) = parts
            .split_last()
            .ok_or_else(|| anyhow!("Path cannot be empty: {raw}"))?;

        for seg in dir_parts {
            let seg_c = CString::new(seg.as_bytes())
                .map_err(|_| anyhow!("Path component contains invalid null byte."))?;
            if create_parents {
                let rc = unsafe { libc::mkdirat(cur_fd.as_raw_fd(), seg_c.as_ptr(), 0o755) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() != Some(libc::EEXIST) {
                        return Err(err).with_context(|| {
                            format!("Failed to create directory inside workspace for '{rel_display}'")
                        });
                    }
                }
            }
            let next_raw = unsafe {
                libc::openat(
                    cur_fd.as_raw_fd(),
                    seg_c.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if next_raw < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(anyhow!(
                        "Blocked symlink directory escape outside workspace jail: '{rel_display}'"
                    ));
                }
                return Err(err).with_context(|| {
                    format!("Failed to traverse workspace directory for '{rel_display}'")
                });
            }
            cur_fd = unsafe { OwnedFd::from_raw_fd(next_raw) };
        }

        let name_c = CString::new(file_part.as_bytes())
            .map_err(|_| anyhow!("Filename contains invalid null byte."))?;
        Ok((cur_fd, name_c, rel_display))
    }

    #[cfg(unix)]
    fn open_file_nofollow_read(
        parent_fd: &OwnedFd,
        name_c: &CString,
        rel_display: &str,
    ) -> std::result::Result<fs::File, anyhow::Error> {
        let raw_fd = unsafe {
            libc::openat(
                parent_fd.as_raw_fd(),
                name_c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if raw_fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ELOOP) {
                return Err(anyhow!(
                    "Blocked symlink escape outside workspace jail: '{rel_display}'"
                ));
            }
            return Err(err).with_context(|| format!("Failed to open '{rel_display}'"));
        }
        let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        Ok(fs::File::from(owned))
    }

    /// Reads a regular workspace file without following symlinks at any component.
    /// When `max_bytes` is provided, enforces the limit via `fstat` before reading bytes.
    pub fn read_file_jailed_nofollow(
        &self,
        raw_path: &str,
        max_bytes: Option<u64>,
    ) -> Result<(Vec<u8>, fs::Metadata, String)> {
        #[cfg(unix)]
        {
            let (parent_fd, name_c, rel_display) = self.open_parent_dirfd_jailed(raw_path, false)?;
            let mut file = Self::open_file_nofollow_read(&parent_fd, &name_c, &rel_display)?;
            let meta = file.metadata()?;
            if !meta.is_file() {
                return Err(anyhow!("Not a regular file: {rel_display}"));
            }
            if let Some(limit) = max_bytes {
                if meta.len() > limit {
                    return Err(anyhow!(
                        "File exceeds max_file_kb limit ({} KB > {} KB): {rel_display}",
                        meta.len() / 1024,
                        limit / 1024
                    ));
                }
            }
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            Ok((bytes, meta, rel_display))
        }
        #[cfg(not(unix))]
        {
            let resolved = self.resolve_jailed_path(raw_path, false)?;
            let rel_display = self.relative_display(&resolved);
            let mut file = fs::File::open(&resolved)?;
            let meta = file.metadata()?;
            if !meta.is_file() {
                return Err(anyhow!("Not a regular file: {rel_display}"));
            }
            if let Some(limit) = max_bytes {
                if meta.len() > limit {
                    return Err(anyhow!(
                        "File exceeds max_file_kb limit ({} KB > {} KB): {rel_display}",
                        meta.len() / 1024,
                        limit / 1024
                    ));
                }
            }
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            Ok((bytes, meta, rel_display))
        }
    }

    /// Reads file metadata inside the workspace jail without following symlinks.
    pub fn stat_jailed_nofollow(&self, raw_path: &str) -> Result<fs::Metadata> {
        #[cfg(unix)]
        {
            let (parent_fd, name_c, rel_display) = self.open_parent_dirfd_jailed(raw_path, false)?;
            let file = Self::open_file_nofollow_read(&parent_fd, &name_c, &rel_display)?;
            let meta = file.metadata()?;
            Ok(meta)
        }
        #[cfg(not(unix))]
        {
            let resolved = self.resolve_jailed_path(raw_path, false)?;
            let meta = fs::symlink_metadata(&resolved)?;
            if meta.file_type().is_symlink() {
                return Err(anyhow!(
                    "Blocked symlink escape outside workspace jail: '{}'",
                    self.relative_display(&resolved)
                ));
            }
            Ok(meta)
        }
    }

    /// Exclusively creates a new regular file inside the jailed workspace without following symlinks.
    pub fn create_file_exclusive_jailed(
        &self,
        raw_path: &str,
        bytes: &[u8],
    ) -> Result<(PathBuf, String)> {
        #[cfg(unix)]
        {
            let (parent_fd, name_c, rel_display) = self.open_parent_dirfd_jailed(raw_path, true)?;
            let raw_fd = unsafe {
                libc::openat(
                    parent_fd.as_raw_fd(),
                    name_c.as_ptr(),
                    libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    0o644 as libc::c_uint,
                )
            };
            if raw_fd < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EEXIST) {
                    return Err(anyhow!(
                        "Aborted CREATE: '{rel_display}' already exists on disk."
                    ));
                }
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(anyhow!(
                        "Blocked symlink escape on CREATE: '{rel_display}'"
                    ));
                }
                return Err(err).with_context(|| {
                    format!("Refusing to overwrite or create '{rel_display}'")
                });
            }
            let mut file = fs::File::from(unsafe { OwnedFd::from_raw_fd(raw_fd) });
            if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
                unsafe {
                    libc::unlinkat(parent_fd.as_raw_fd(), name_c.as_ptr(), 0);
                }
                return Err(err).with_context(|| format!("Failed to write '{rel_display}'"));
            }
            unsafe {
                let _ = libc::fsync(parent_fd.as_raw_fd());
            }
            Ok((self.root.join(&rel_display), rel_display))
        }
        #[cfg(not(unix))]
        {
            let target = self.resolve_jailed_path(raw_path, true)?;
            let rel_display = self.relative_display(&target);
            if target.exists() {
                return Err(anyhow!(
                    "Aborted CREATE: '{rel_display}' already exists on disk."
                ));
            }
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)
                .with_context(|| format!("Refusing to overwrite or create '{rel_display}'"))?;
            file.write_all(bytes)
                .and_then(|()| file.sync_all())
                .with_context(|| format!("Failed to write '{rel_display}'"))?;
            Ok((target, rel_display))
        }
    }

    /// Atomically writes a jailed file via temp file + `renameat` inside the validated parent dirfd.
    /// When `expected_hash` is provided and the file exists, verifies FNV-1a on the opened fd first.
    pub fn atomic_write_jailed(
        &self,
        raw_path: &str,
        bytes: &[u8],
        expected_hash: Option<u64>,
        allow_missing: bool,
    ) -> Result<(PathBuf, String, Option<Vec<u8>>)> {
        #[cfg(unix)]
        {
            let (parent_fd, name_c, rel_display) =
                self.open_parent_dirfd_jailed(raw_path, allow_missing)?;

            let mut mode: libc::mode_t = 0o644;
            let mut previous: Option<Vec<u8>> = None;

            let open_res = unsafe {
                libc::openat(
                    parent_fd.as_raw_fd(),
                    name_c.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if open_res < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(anyhow!(
                        "Blocked symlink escape outside workspace jail: '{rel_display}'"
                    ));
                }
                if !(allow_missing && err.raw_os_error() == Some(libc::ENOENT)) {
                    return Err(err).with_context(|| {
                        format!(
                            "Aborted MODIFY: '{rel_display}' could not be re-read (deleted or moved since preview)"
                        )
                    });
                }
            } else {
                let mut existing = fs::File::from(unsafe { OwnedFd::from_raw_fd(open_res) });
                let meta = existing.metadata()?;
                if !meta.is_file() {
                    return Err(anyhow!("Not a regular file: '{rel_display}'"));
                }
                mode = (meta.permissions().mode() & 0o777) as libc::mode_t;
                let mut cur = Vec::new();
                existing.read_to_end(&mut cur)?;
                if let Some(expected) = expected_hash {
                    if fnv1a_bytes(&cur) != expected {
                        return Err(anyhow!(
                            "Aborted MODIFY: '{rel_display}' changed on disk since diff preview. Regenerate or re-run /diff."
                        ));
                    }
                }
                previous = Some(cur);
            }

            let pid = std::process::id();
            let mut tmp_pair: Option<(fs::File, CString)> = None;
            for _ in 0..16 {
                let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp_name = format!(".cinder.tmp.{pid}.{seq}");
                let tmp_c = CString::new(tmp_name)
                    .map_err(|_| anyhow!("Temp filename contains null byte."))?;
                let tmp_fd = unsafe {
                    libc::openat(
                        parent_fd.as_raw_fd(),
                        tmp_c.as_ptr(),
                        libc::O_WRONLY
                            | libc::O_CREAT
                            | libc::O_EXCL
                            | libc::O_NOFOLLOW
                            | libc::O_CLOEXEC,
                        mode as libc::c_uint,
                    )
                };
                if tmp_fd >= 0 {
                    tmp_pair = Some((
                        fs::File::from(unsafe { OwnedFd::from_raw_fd(tmp_fd) }),
                        tmp_c,
                    ));
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::EEXIST) {
                    return Err(err).with_context(|| {
                        format!("Failed to create atomic temp file for '{rel_display}'")
                    });
                }
            }
            let (mut tmp_file, tmp_c) = tmp_pair
                .ok_or_else(|| anyhow!("Failed to allocate unique temp file for '{rel_display}'"))?;

            if let Err(err) = tmp_file.write_all(bytes) {
                unsafe {
                    libc::unlinkat(parent_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
                }
                return Err(err).with_context(|| format!("Failed to write temp file for '{rel_display}'"));
            }
            if previous.is_some() {
                let rc = unsafe { libc::fchmod(tmp_file.as_raw_fd(), mode) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        libc::unlinkat(parent_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
                    }
                    return Err(err).with_context(|| {
                        format!("Failed to preserve permissions on '{rel_display}'")
                    });
                }
            }
            if let Err(err) = tmp_file.sync_all() {
                unsafe {
                    libc::unlinkat(parent_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
                }
                return Err(err).with_context(|| format!("Failed to sync temp file for '{rel_display}'"));
            }
            drop(tmp_file);

            let rc = unsafe {
                libc::renameat(
                    parent_fd.as_raw_fd(),
                    tmp_c.as_ptr(),
                    parent_fd.as_raw_fd(),
                    name_c.as_ptr(),
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                unsafe {
                    libc::unlinkat(parent_fd.as_raw_fd(), tmp_c.as_ptr(), 0);
                }
                return Err(err).with_context(|| format!("Failed to rename temp file into '{rel_display}'"));
            }
            unsafe {
                let _ = libc::fsync(parent_fd.as_raw_fd());
            }
            Ok((self.root.join(&rel_display), rel_display, previous))
        }
        #[cfg(not(unix))]
        {
            let target = self.resolve_jailed_path(raw_path, allow_missing)?;
            let rel_display = self.relative_display(&target);
            let mut previous: Option<Vec<u8>> = None;
            if target.exists() {
                let cur = fs::read(&target).with_context(|| {
                    format!("Aborted MODIFY: '{rel_display}' could not be re-read")
                })?;
                if let Some(expected) = expected_hash {
                    if fnv1a_bytes(&cur) != expected {
                        return Err(anyhow!(
                            "Aborted MODIFY: '{rel_display}' changed on disk since diff preview. Regenerate or re-run /diff."
                        ));
                    }
                }
                previous = Some(cur);
            } else if !allow_missing {
                return Err(anyhow!("Aborted MODIFY: '{rel_display}' does not exist."));
            } else if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let parent = target
                .parent()
                .ok_or_else(|| anyhow!("Invalid parent directory for '{rel_display}'"))?;
            let tmp_path = parent.join(format!(".cinder.tmp.{}", std::process::id()));
            let mut tmp_file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            if let Err(err) = tmp_file.write_all(bytes).and_then(|()| tmp_file.sync_all()) {
                let _ = fs::remove_file(&tmp_path);
                return Err(err.into());
            }
            drop(tmp_file);
            if let Err(err) = fs::rename(&tmp_path, &target) {
                let _ = fs::remove_file(&tmp_path);
                return Err(err.into());
            }
            Ok((target, rel_display, previous))
        }
    }

    /// Removes a newly created workspace file without following symlinks, verifying its FNV-1a hash
    /// on the opened fd before unlinking. Returns `Ok(false)` if already absent.
    pub fn remove_file_jailed_verified(&self, raw_path: &str, expected_hash: u64) -> Result<bool> {
        #[cfg(unix)]
        {
            let (parent_fd, name_c, rel_display) = self.open_parent_dirfd_jailed(raw_path, false)?;
            let open_res = unsafe {
                libc::openat(
                    parent_fd.as_raw_fd(),
                    name_c.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if open_res < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENOENT) {
                    return Ok(false);
                }
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(anyhow!(
                        "Aborted /undo: '{rel_display}' is a symlink; refusing to follow or delete."
                    ));
                }
                return Err(err).with_context(|| {
                    format!("Aborted /undo: failed to inspect '{rel_display}' before removing")
                });
            }
            let mut file = fs::File::from(unsafe { OwnedFd::from_raw_fd(open_res) });
            let mut open_stat: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(file.as_raw_fd(), &mut open_stat) } < 0 {
                return Err(std::io::Error::last_os_error()).with_context(|| {
                    format!("Aborted /undo: failed to stat opened fd for '{rel_display}'")
                });
            }
            if (open_stat.st_mode & libc::S_IFMT) != libc::S_IFREG {
                return Err(anyhow!(
                    "Aborted /undo: '{rel_display}' is not a regular file."
                ));
            }
            let expected_dev = open_stat.st_dev;
            let expected_ino = open_stat.st_ino;
            let mut cur = Vec::new();
            file.read_to_end(&mut cur)?;
            if fnv1a_bytes(&cur) != expected_hash {
                return Err(anyhow!(
                    "Aborted /undo: created file '{rel_display}' was modified externally. Refusing to delete it."
                ));
            }
            drop(file);
            // Narrow the check-to-unlink race using a same-parent-dirfd quarantine rename:
            // move the entry to a hidden temp name inside parent_fd, re-open with O_NOFOLLOW,
            // verify (st_dev, st_ino) and content hash on the moved fd, and only then unlinkat
            // the temp name. If identity mismatches, refuse to delete the unexpected file.
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".cinder-rm-{}-{seq}", std::process::id());
            let tmp_name_c = CString::new(tmp_name.as_str())
                .map_err(|_| anyhow!("Invalid quarantine filename for '{rel_display}'"))?;
            let ren_rc = unsafe {
                libc::renameat(
                    parent_fd.as_raw_fd(),
                    name_c.as_ptr(),
                    parent_fd.as_raw_fd(),
                    tmp_name_c.as_ptr(),
                )
            };
            if ren_rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENOENT) {
                    return Ok(false);
                }
                return Err(err).with_context(|| {
                    format!("Aborted /undo: failed to quarantine '{rel_display}' before unlinking")
                });
            }
            let tmp_fd = unsafe {
                libc::openat(
                    parent_fd.as_raw_fd(),
                    tmp_name_c.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if tmp_fd < 0 {
                let err = std::io::Error::last_os_error();
                return Err(anyhow!(
                    "Aborted /undo: '{rel_display}' was already moved to quarantine entry '{tmp_name}' (NOT deleted) and could not be safely reopened ({err}). Inspect and remove '{tmp_name}' manually."
                ));
            }
            let mut moved = fs::File::from(unsafe { OwnedFd::from_raw_fd(tmp_fd) });
            let mut moved_stat: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(moved.as_raw_fd(), &mut moved_stat) } < 0 {
                let err = std::io::Error::last_os_error();
                return Err(anyhow!(
                    "Aborted /undo: '{rel_display}' was moved to quarantine entry '{tmp_name}' (NOT deleted), but fstat failed ({err}). Inspect and remove '{tmp_name}' manually."
                ));
            }
            if (moved_stat.st_mode & libc::S_IFMT) != libc::S_IFREG
                || moved_stat.st_dev != expected_dev
                || moved_stat.st_ino != expected_ino
            {
                return Err(anyhow!(
                    "Aborted /undo: '{rel_display}' was moved to quarantine entry '{tmp_name}' (NOT deleted), but its file identity changed. Inspect and remove '{tmp_name}' manually."
                ));
            }
            let mut moved_bytes = Vec::new();
            moved.read_to_end(&mut moved_bytes).with_context(|| {
                format!(
                    "Aborted /undo: '{rel_display}' was moved to quarantine entry '{tmp_name}' (NOT deleted), and reading it for verification failed. Inspect and remove '{tmp_name}' manually."
                )
            })?;
            if fnv1a_bytes(&moved_bytes) != expected_hash {
                return Err(anyhow!(
                    "Aborted /undo: '{rel_display}' was moved to quarantine entry '{tmp_name}' (NOT deleted), because its hash failed verification. Inspect and remove '{tmp_name}' manually."
                ));
            }
            drop(moved);
            let rc = unsafe { libc::unlinkat(parent_fd.as_raw_fd(), tmp_name_c.as_ptr(), 0) };
            if rc < 0 {
                return Err(std::io::Error::last_os_error()).with_context(|| {
                    format!("Failed to remove quarantined file '{tmp_name}' for '{rel_display}'")
                });
            }
            Ok(true)
        }
        #[cfg(not(unix))]
        {
            let target = self.resolve_jailed_path(raw_path, true)?;
            let rel_display = self.relative_display(&target);
            if !target.exists() {
                return Ok(false);
            }
            let cur = fs::read(&target).with_context(|| {
                format!("Aborted /undo: failed to inspect '{rel_display}' before removing")
            })?;
            if fnv1a_bytes(&cur) != expected_hash {
                return Err(anyhow!(
                    "Aborted /undo: created file '{rel_display}' was modified externally. Refusing to delete it."
                ));
            }
            fs::remove_file(&target)
                .with_context(|| format!("Failed to remove created file '{rel_display}'"))?;
            Ok(true)
        }
    }

    fn walker(&self, max_depth: Option<usize>) -> ignore::Walk {
        let root_clone = self.root.clone();
        let mut builder = WalkBuilder::new(&self.root);
        builder
            .hidden(false)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .follow_links(false)
            .max_depth(max_depth)
            .sort_by_file_path(|a, b| a.cmp(b))
            .filter_entry(move |entry| {
                if entry.path() == root_clone {
                    return true;
                }
                if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                    let name = entry.file_name().to_string_lossy();
                    if IGNORED_DIRS.iter().any(|skip| *skip == name.as_ref()) {
                        return false;
                    }
                }
                true
            });
        builder.build()
    }

    /// List all readable non-ignored workspace file paths relative to root.
    pub fn list_files(&self) -> Vec<String> {
        let mut out = Vec::new();
        for item in self.walker(Some(10)).flatten() {
            if !item.file_type().is_some_and(|ft| ft.is_file()) {
                continue;
            }
            if let Ok(meta) = item.metadata() {
                if meta.len() > self.max_file_bytes {
                    continue;
                }
            }
            out.push(self.relative_display(item.path()));
        }
        out.sort();
        out
    }

    /// Render a bounded-depth tree honoring .gitignore, ignored dirs, and max size.
    pub fn list_tree(&self, max_depth: usize) -> Vec<TreeEntry> {
        let mut out = Vec::new();
        for item in self.walker(Some(max_depth.max(1))).flatten() {
            if item.path() == self.root {
                continue;
            }
            let is_dir = item.file_type().is_some_and(|ft| ft.is_dir());
            let is_file = item.file_type().is_some_and(|ft| ft.is_file());
            if !is_dir && !is_file {
                continue;
            }
            let size_bytes = if is_file {
                item.metadata().map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            if is_file && size_bytes > self.max_file_bytes {
                continue;
            }
            let depth = item.depth().saturating_sub(1);
            let display_name = item.file_name().to_string_lossy().to_string();
            out.push(TreeEntry {
                rel_path: self.relative_display(item.path()),
                display_name,
                depth,
                is_dir,
                size_bytes,
            });
        }
        out
    }

    pub fn format_tree_text(&self, max_depth: usize) -> String {
        let entries = self.list_tree(max_depth);
        if entries.is_empty() {
            return "(empty workspace)".to_string();
        }
        let mut lines = vec![format!("{}/", self.root_name())];
        for e in entries.iter().take(200) {
            let indent = "  ".repeat(e.depth);
            if e.is_dir {
                lines.push(format!("{indent}├─ {}/", e.display_name));
            } else {
                let sz = if e.size_bytes >= 1024 {
                    format!("{:.1}K", e.size_bytes as f64 / 1024.0)
                } else {
                    format!("{}B", e.size_bytes)
                };
                lines.push(format!("{indent}├─ {} ({sz})", e.display_name));
            }
        }
        if entries.len() > 200 {
            lines.push(format!("… ({} more entries omitted)", entries.len() - 200));
        }
        lines.join("\n")
    }

    pub fn read_file_for_context(&self, raw_path: &str) -> Result<AttachedFile> {
        let (bytes, meta, rel_path) =
            self.read_file_jailed_nofollow(raw_path, Some(self.max_file_bytes))?;
        if is_binary_bytes(&bytes) {
            return Err(anyhow!("Skipped binary file: {raw_path}"));
        }
        let mtime_secs = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        let content_hash = fnv1a_bytes(&bytes);
        let content = String::from_utf8(bytes)
            .map_err(|_| anyhow!("File is not valid UTF-8 text: {raw_path}"))?;
        let approx_tokens = (content.chars().count() as f64 / 4.0).ceil() as usize;
        Ok(AttachedFile {
            rel_path,
            content,
            size_bytes: meta.len(),
            approx_tokens,
            mtime_secs,
            content_hash,
            is_virtual: false,
        })
    }

    pub fn check_attached_stale(&self, attached: &AttachedFile) -> bool {
        if attached.is_virtual {
            if attached.rel_path == "@diff" {
                let current = self.git_unstaged_diff(256 * 1024).unwrap_or_default();
                return fnv1a_bytes(current.as_bytes()) != attached.content_hash;
            }
            return false;
        }
        let Ok(meta) = self.stat_jailed_nofollow(&attached.rel_path) else {
            return true;
        };
        if !meta.is_file() {
            return true;
        }
        let cur_mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        if let (Some(prev), Some(cur)) = (attached.mtime_secs, cur_mtime) {
            if prev == cur && meta.len() == attached.size_bytes {
                return false;
            }
        }
        let Ok((bytes, _, _)) =
            self.read_file_jailed_nofollow(&attached.rel_path, Some(self.max_file_bytes))
        else {
            return true;
        };
        fnv1a_bytes(&bytes) != attached.content_hash
    }

    /// Fast read-only case-insensitive search across workspace text files.
    pub fn grep(&self, pattern: &str, max_hits: usize) -> Result<Vec<GrepHit>> {
        let needle = pattern.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return Err(anyhow!("Search pattern cannot be empty."));
        }
        let mut hits = Vec::new();
        for item in self.walker(Some(10)).flatten() {
            if !item.file_type().is_some_and(|ft| ft.is_file()) {
                continue;
            }
            let rel = self.relative_display(item.path());
            let Ok((bytes, _, _)) =
                self.read_file_jailed_nofollow(&rel, Some(self.max_file_bytes))
            else {
                continue;
            };
            if is_binary_bytes(&bytes) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else { continue };
            for (idx, line) in text.lines().enumerate() {
                if line.to_ascii_lowercase().contains(&needle) {
                    hits.push(GrepHit {
                        rel_path: rel.clone(),
                        line_number: idx + 1,
                        snippet: line.trim().chars().take(120).collect(),
                    });
                    if hits.len() >= max_hits {
                        return Ok(hits);
                    }
                }
            }
        }
        Ok(hits)
    }

    /// Gentle read-only git status inspection before entering edit mode.
    pub fn git_status(&self) -> GitStatus {
        let output = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args(["status", "--porcelain"])
            .output();

        let Ok(out) = output else {
            return GitStatus::NotARepo;
        };
        if !out.status.success() {
            return GitStatus::NotARepo;
        }
        let count = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count();
        if count == 0 {
            GitStatus::Clean
        } else {
            GitStatus::Dirty(count)
        }
    }
    /// Safe read-only git summary (branch, porcelain status, staged/unstaged diff stats).
    pub fn git_summary(&self) -> GitSummary {
        let branch_out = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .output();
        let Ok(branch_res) = branch_out else {
            return GitSummary {
                is_repo: false,
                branch: String::new(),
                status_lines: Vec::new(),
                staged_stat: String::new(),
                unstaged_stat: String::new(),
                error: Some("git executable not found on PATH.".to_string()),
            };
        };
        if !branch_res.status.success() {
            return GitSummary {
                is_repo: false,
                branch: String::new(),
                status_lines: Vec::new(),
                staged_stat: String::new(),
                unstaged_stat: String::new(),
                error: Some("Current workspace is not a git repository.".to_string()),
            };
        }
        let branch = String::from_utf8_lossy(&branch_res.stdout).trim().to_string();
        let status_lines = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args(["status", "--porcelain"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| l.to_string())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let staged_stat = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args(["diff", "--cached", "--stat"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim_end().to_string())
            .unwrap_or_default();
        let unstaged_stat = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args(["diff", "--stat"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim_end().to_string())
            .unwrap_or_default();

        GitSummary {
            is_repo: true,
            branch,
            status_lines,
            staged_stat,
            unstaged_stat,
            error: None,
        }
    }

    /// Read-only unstaged git diff capped at max_bytes for @diff context attachment.
    pub fn git_unstaged_diff(&self, max_bytes: usize) -> Result<String> {
        let out = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args(["diff", "--no-color"])
            .output()
            .context("Failed to execute git diff (is git installed?)")?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(anyhow!(
                "git diff failed: {}",
                if err.is_empty() { "not a git repository" } else { &err }
            ));
        }
        let mut text = String::from_utf8_lossy(&out.stdout).to_string();
        if text.len() > max_bytes {
            let mut end = max_bytes;
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            text.truncate(end);
            text.push_str("\n... [truncated by Cinder max_file_kb limit]\n");
        }
        Ok(text)
    }

    /// Loads `.cinder/memory.md` through the jailed nofollow reader, binary filter,
    /// secret guard (auto-redaction), and configurable UTF-8-safe byte cap.
    pub fn load_project_memory(&self, max_bytes: usize) -> ProjectMemoryState {
        let mut state = ProjectMemoryState {
            path: PROJECT_MEMORY_REL_PATH.to_string(),
            ..Default::default()
        };
        let hard_read_cap = (max_bytes.max(256) as u64).saturating_mul(4).max(32 * 1024);
        let (bytes, _meta, rel_display) =
            match self.read_file_jailed_nofollow(PROJECT_MEMORY_REL_PATH, Some(hard_read_cap)) {
                Ok(res) => res,
                Err(err) => {
                    let msg = err.to_string();
                    if msg.contains("symlink") || msg.contains("exceeds") || msg.contains("Not a regular file") {
                        state.blocked_reason = Some(msg);
                    }
                    return state;
                }
            };
        state.path = rel_display;
        state.raw_bytes = bytes.len();
        if is_binary_bytes(&bytes) {
            state.blocked_reason = Some("Blocked .cinder/memory.md: file appears to be binary.".to_string());
            return state;
        }
        let text = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                state.blocked_reason = Some("Blocked .cinder/memory.md: file is not valid UTF-8.".to_string());
                return state;
            }
        };
        let findings = detect_secret_patterns(&text);
        let (safe_text, redacted_count) = if findings.is_empty() {
            (text, 0)
        } else {
            redact_secrets(&text)
        };
        let (capped, truncated) = truncate_utf8_bytes(&safe_text, max_bytes.max(256));
        state.loaded = !capped.trim().is_empty();
        state.content = capped;
        state.truncated = truncated;
        state.redacted_count = redacted_count;
        state.secret_findings = findings;
        state
    }

    /// Exclusively creates `.cinder/memory.md` with `create_new(true)` / `O_CREAT | O_EXCL | O_NOFOLLOW`.
    pub fn create_project_memory_template(&self) -> Result<String> {
        let (_, rel) =
            self.create_file_exclusive_jailed(PROJECT_MEMORY_REL_PATH, PROJECT_MEMORY_TEMPLATE.as_bytes())?;
        Ok(rel)
    }

    /// Pure local filename + token/keyword relevance scorer for `/suggest-files` and `@auto`.
    /// Pre-scores by path/filename first and caps content reads to `MAX_SUGGEST_CONTENT_READS`.
    /// Respects `.gitignore`, `max_file_bytes`, binary filter, and secret filename guard.
    pub fn suggest_files(&self, query: &str, max_results: usize) -> Vec<SuggestedFile> {
        self.suggest_files_capped(query, max_results, MAX_SUGGEST_CONTENT_READS)
    }

    pub fn suggest_files_capped(
        &self,
        query: &str,
        max_results: usize,
        max_content_reads: usize,
    ) -> Vec<SuggestedFile> {
        let tokens = tokenize_search_query(query);
        if tokens.is_empty() || max_results == 0 || max_content_reads == 0 {
            return Vec::new();
        }
        // Pass 1: cheap metadata/path pre-scoring without reading file contents.
        let mut candidates: Vec<(u32, String)> = Vec::new();
        for item in self.walker(Some(10)).flatten() {
            if !item.file_type().is_some_and(|ft| ft.is_file()) {
                continue;
            }
            let rel = self.relative_display(item.path());
            if detect_secret_filename(&rel) {
                continue;
            }
            let path_score = score_path_only(&tokens, &rel);
            candidates.push((path_score, rel));
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        candidates.truncate(max_content_reads);

        // Pass 2: read and score contents for only the top capped candidates.
        let mut results = Vec::new();
        for (_, rel) in candidates {
            let Ok((bytes, meta, _)) =
                self.read_file_jailed_nofollow(&rel, Some(self.max_file_bytes))
            else {
                continue;
            };
            if is_binary_bytes(&bytes) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            let (score, reason) = score_query_against_file(&tokens, &rel, &text);
            if score == 0 {
                continue;
            }
            let approx_tokens = (text.chars().count() as f64 / 4.0).ceil() as usize;
            let has_secrets = !detect_secret_patterns(&text).is_empty();
            results.push(SuggestedFile {
                rel_path: rel,
                score,
                size_bytes: meta.len(),
                approx_tokens,
                reason,
                has_secrets,
            });
        }
        results.sort_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.approx_tokens.cmp(&b.approx_tokens))
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });
        results.truncate(max_results);
        results
    }
}

fn score_path_only(tokens: &[String], rel_path: &str) -> u32 {
    let path_lower = rel_path.replace('\\', "/").to_ascii_lowercase();
    let file_name = path_lower.rsplit('/').next().unwrap_or(&path_lower);
    let stem = file_name.split('.').next().unwrap_or(file_name);
    let mut score = 0u32;
    for tok in tokens {
        if stem == tok.as_str() {
            score += 60;
        } else if file_name.contains(tok.as_str()) {
            score += 28;
        } else if path_lower.contains(tok.as_str()) {
            score += 16;
        }
    }
    score
}

pub fn truncate_utf8_bytes(input: &str, max_bytes: usize) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_string(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    (input[..end].to_string(), true)
}

const QUERY_STOP_WORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "have", "what", "when",
    "where", "which", "would", "could", "should", "about", "there", "please", "help", "make",
    "fix", "add", "update", "change", "auto", "file", "files", "code", "how", "why", "can",
];

pub fn tokenize_search_query(query: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for raw in query.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')) {
        let lower = raw.trim_matches('.').to_ascii_lowercase();
        if lower.len() < 2 {
            continue;
        }
        if QUERY_STOP_WORDS.contains(&lower.as_str()) {
            continue;
        }
        if !tokens.contains(&lower) {
            tokens.push(lower);
        }
        if tokens.len() >= 12 {
            break;
        }
    }
    tokens
}

fn is_symbol_definition_line(line_lower: &str, tok: &str) -> bool {
    for prefix in [
        "fn ", "pub fn ", "async fn ", "pub async fn ", "struct ", "pub struct ", "enum ",
        "pub enum ", "trait ", "pub trait ", "type ", "pub type ", "const ", "pub const ",
        "class ", "def ", "function ", "export function ", "export const ", "interface ",
        "export interface ", "impl ", "mod ", "pub mod ",
    ] {
        if let Some(idx) = line_lower.find(prefix) {
            let after = &line_lower[idx + prefix.len()..];
            if after.starts_with(tok) {
                return true;
            }
        }
    }
    false
}

pub fn score_query_against_file(tokens: &[String], rel_path: &str, content: &str) -> (u32, String) {
    let path_lower = rel_path.replace('\\', "/").to_ascii_lowercase();
    let file_name = path_lower.rsplit('/').next().unwrap_or(&path_lower);
    let stem = file_name.split('.').next().unwrap_or(file_name);
    let content_lower = content.to_ascii_lowercase();

    let mut score = 0u32;
    let mut matched_tokens = 0u32;
    let mut reasons: Vec<String> = Vec::new();

    for tok in tokens {
        let mut hit = false;
        if stem == tok.as_str() {
            score += 60;
            hit = true;
            if reasons.len() < 2 {
                reasons.push(format!("name:{tok}"));
            }
        } else if file_name.contains(tok.as_str()) {
            score += 28;
            hit = true;
            if reasons.len() < 2 {
                reasons.push(format!("file:{tok}"));
            }
        } else if path_lower.contains(tok.as_str()) {
            score += 16;
            hit = true;
            if reasons.len() < 2 {
                reasons.push(format!("path:{tok}"));
            }
        }

        let mut sym_hit = false;
        let mut freq = 0u32;
        for line in content_lower.lines() {
            if !line.contains(tok.as_str()) {
                continue;
            }
            if !sym_hit && is_symbol_definition_line(line.trim_start(), tok) {
                sym_hit = true;
            }
            freq = freq.saturating_add(1);
            if freq >= 18 && sym_hit {
                break;
            }
        }
        if sym_hit {
            score += 20;
            hit = true;
            if reasons.len() < 2 {
                reasons.push(format!("def:{tok}"));
            }
        }
        if freq > 0 {
            score += freq.min(18);
            hit = true;
            if reasons.len() < 2 {
                reasons.push(format!("match:{tok}({freq})"));
            }
        }
        if hit {
            matched_tokens += 1;
        }
    }

    if matched_tokens > 1 {
        score += (matched_tokens - 1) * 10;
    }

    let reason = if reasons.is_empty() {
        "keyword".to_string()
    } else {
        reasons.join(", ")
    };
    (score, reason)
}

pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn is_binary_bytes(bytes: &[u8]) -> bool {
    let check_len = bytes.len().min(8192);
    bytes[..check_len].contains(&0)
}

pub fn detect_secret_filename(rel_path: &str) -> bool {
    let lower = rel_path.trim().replace('\\', "/").to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    if matches!(name, ".env.example" | ".env.sample" | ".env.template" | ".env.dist") {
        return false;
    }
    if name == ".env" || name.starts_with(".env.") {
        return true;
    }
    if name.ends_with(".pem")
        || name.ends_with(".key")
        || name.ends_with(".p12")
        || name.ends_with(".pfx")
        || name.ends_with(".kdbx")
    {
        return true;
    }
    matches!(
        name,
        "id_rsa" | "id_ed25519" | "id_ecdsa" | "id_dsa" | ".npmrc" | ".pypirc" | ".netrc"
    ) || name.starts_with("credentials")
        || name.contains("secret")
        || name == "service-account.json"
}

fn is_private_key_begin(trimmed: &str) -> bool {
    trimmed.contains("BEGIN ")
        && (trimmed.contains("PRIVATE KEY-----") || trimmed.contains("PRIVATE KEY BLOCK-----"))
}

fn is_private_key_end(trimmed: &str) -> bool {
    trimmed.contains("END ")
        && (trimmed.contains("PRIVATE KEY-----") || trimmed.contains("PRIVATE KEY BLOCK-----"))
}

fn line_secret_kind(line: &str) -> Option<&'static str> {
    let trimmed = line.trim();
    if trimmed.contains("PRIVATE KEY-----") || trimmed.contains("PRIVATE KEY BLOCK-----") {
        return Some("private key header");
    }
    if trimmed.contains("AKIA") && has_prefixed_token(trimmed, "AKIA", 20) {
        return Some("AWS access key");
    }
    for (prefix, label, min_len) in [
        ("ghp_", "GitHub token", 20),
        ("gho_", "GitHub OAuth token", 20),
        ("ghu_", "GitHub user token", 20),
        ("ghs_", "GitHub server token", 20),
        ("ghr_", "GitHub refresh token", 20),
        ("github_pat_", "GitHub PAT", 24),
        ("xoxb-", "Slack bot token", 20),
        ("xoxp-", "Slack user token", 20),
        ("xapp-", "Slack app token", 24),
        ("AIza", "API key pattern", 28),
        ("sk-", "secret key pattern", 24),
        ("sq0atp-", "Square token", 20),
    ] {
        if has_prefixed_token(trimmed, prefix, min_len) {
            return Some(label);
        }
    }
    // Compact-body tokens: strict alphanumeric runs avoid matching
    // identifiers such as `npm_config_*` or hyphenated `pypi-*` package names.
    if has_compact_token(trimmed, "npm_", 30) {
        return Some("npm token");
    }
    if has_pypi_token(trimmed) {
        return Some("PyPI token");
    }
    if find_discord_token(trimmed).is_some() {
        return Some("Discord token");
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some((k, v)) = lower.split_once('=').or_else(|| lower.split_once(':')) {
        let key = k
            .trim()
            .trim_matches(|c: char| matches!(c, '"' | '\'' | '{' | '[' | ' '));
        let val = v.trim().trim_matches('"').trim_matches('\'');
        let sensitive_key = key.ends_with("api_key")
            || key.ends_with("secret")
            || key.ends_with("secret_key")
            || key.ends_with("password")
            || key.ends_with("access_token")
            || key.ends_with("private_key");
        if sensitive_key
            && val.len() >= 10
            && !val.contains("your_")
            && !val.contains("example")
            && !val.contains("placeholder")
            && !val.contains("redacted_by_cinder")
        {
            return Some("credential assignment");
        }
    }
    None
}

fn has_prefixed_token(line: &str, prefix: &str, min_len: usize) -> bool {
    let mut rest = line;
    while let Some(pos) = rest.find(prefix) {
        let candidate = &rest[pos..];
        let len = candidate
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .count();
        if len >= min_len {
            return true;
        }
        rest = &rest[pos + prefix.len()..];
    }
    false
}

/// Like [`has_prefixed_token`], but the body immediately after `prefix` must
/// be a long run of ASCII alphanumerics (no `_`/`-` separators). This keeps
/// `npm_config_*` variables and `pypi-some-package` names from matching.
fn has_compact_token(line: &str, prefix: &str, min_body: usize) -> bool {
    let mut rest = line;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        let body_len = after.chars().take_while(char::is_ascii_alphanumeric).count();
        if body_len >= min_body {
            return true;
        }
        rest = &rest[pos + prefix.len()..];
    }
    false
}

/// Detects a PyPI API token (`pypi-` + a long base64 body).
///
/// The body is long, mixed-case and digit-bearing, unlike lowercase
/// hyphenated package names such as `pypi-some-package`, which keeps false
/// positives out of ordinary dependency lines.
fn has_pypi_token(line: &str) -> bool {
    let prefix = "pypi-";
    let mut rest = line;
    while let Some(pos) = rest.find(prefix) {
        let body = &rest[pos + prefix.len()..];
        let run: String = body
            .chars()
            .take_while(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '_' | '-')
            })
            .collect();
        if run.len() >= 50
            && run.chars().any(|c| c.is_ascii_uppercase())
            && run.chars().any(|c| c.is_ascii_digit())
        {
            return true;
        }
        rest = &rest[pos + prefix.len()..];
    }
    false
}

/// Finds a Discord token in a line by splitting on common assignment, quote
/// and punctuation delimiters.
fn find_discord_token(line: &str) -> Option<&str> {
    line.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\''
                    | '`'
                    | '='
                    | ':'
                    | ','
                    | ';'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '<'
                    | '>'
            )
    })
    .find(|candidate| looks_like_discord_token(candidate))
}

/// Discord tokens are `id_base64url.timestamp_base64url.signature_base64url`;
/// the first segment decodes to the numeric snowflake user id. Requiring the
/// decoded id to be digits rejects structurally similar JWTs.
fn looks_like_discord_token(candidate: &str) -> bool {
    let parts: Vec<&str> = candidate.split('.').collect();
    if parts.len() != 3 {
        return false;
    }
    let (id_b64, ts_b64, sig) = (parts[0], parts[1], parts[2]);
    if id_b64.len() < 15 || ts_b64.len() < 4 || sig.len() < 20 {
        return false;
    }
    let base64url_char =
        |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    if !parts
        .iter()
        .all(|p| !p.is_empty() && p.chars().all(base64url_char))
    {
        return false;
    }
    match decode_base64url(id_b64) {
        Some(id) if !id.is_empty() => id.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

/// Minimal unpadded base64url decoder used to validate token structure.
fn decode_base64url(input: &str) -> Option<Vec<u8>> {
    fn sextet(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'-' => Some(62),
            b'_' => Some(63),
            _ => None,
        }
    }

    let mut accum = 0u32;
    let mut bits = 0u32;
    let mut out = Vec::new();
    for &b in input.as_bytes() {
        accum = (accum << 6) | sextet(b)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((accum >> bits) as u8);
            accum &= (1u32 << bits).saturating_sub(1);
        }
    }
    Some(out)
}

pub fn detect_secret_patterns(content: &str) -> Vec<SecretFinding> {
    let mut findings = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        if let Some(kind) = line_secret_kind(line) {
            let preview: String = line.trim().chars().take(40).collect();
            let preview = if line.trim().chars().count() > 40 {
                format!("{preview}…")
            } else {
                preview
            };
            findings.push(SecretFinding {
                kind: kind.to_string(),
                line_number: idx + 1,
                preview,
            });
            if findings.len() >= 12 {
                break;
            }
        }
    }
    findings
}

fn push_redacted_or_line(line: &str, out_lines: &mut Vec<String>, count: &mut usize) {
    if line_secret_kind(line).is_some() {
        *count += 1;
        if let Some((lhs, _)) = line.split_once('=') {
            out_lines.push(format!("{lhs}=[REDACTED_BY_CINDER]"));
        } else if let Some((lhs, _)) = line.split_once(':') {
            out_lines.push(format!("{lhs}: [REDACTED_BY_CINDER]"));
        } else {
            out_lines.push("[REDACTED_BY_CINDER]".to_string());
        }
    } else {
        out_lines.push(line.to_string());
    }
}

pub fn redact_secrets(content: &str) -> (String, usize) {
    const MAX_UNCLOSED_KEY_LINES: usize = 120;

    let mut out_lines = Vec::new();
    let mut count = 0usize;
    let mut in_private_key = false;
    let mut buffered_key_lines: Vec<&str> = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if !in_private_key && is_private_key_begin(trimmed) {
            in_private_key = true;
            buffered_key_lines.clear();
            continue;
        }
        if in_private_key {
            if is_private_key_end(trimmed) {
                in_private_key = false;
                buffered_key_lines.clear();
                count += 1;
                out_lines.push("[REDACTED_BY_CINDER]".to_string());
                continue;
            }
            buffered_key_lines.push(line);
            if buffered_key_lines.len() >= MAX_UNCLOSED_KEY_LINES {
                in_private_key = false;
                count += 1;
                out_lines.push(
                    "[REDACTED_BY_CINDER] (unclosed private-key header — scanning remaining lines individually)"
                        .to_string(),
                );
                for b_line in buffered_key_lines.drain(..) {
                    push_redacted_or_line(b_line, &mut out_lines, &mut count);
                }
            }
            continue;
        }
        push_redacted_or_line(line, &mut out_lines, &mut count);
    }

    if in_private_key {
        count += 1;
        out_lines.push(
            "[REDACTED_BY_CINDER] (unclosed private-key header — scanning remaining lines individually)"
                .to_string(),
        );
        for b_line in buffered_key_lines.drain(..) {
            push_redacted_or_line(b_line, &mut out_lines, &mut count);
        }
    }

    let mut result = out_lines.join("\n");
    if content.ends_with('\n') && !result.ends_with('\n') {
        result.push('\n');
    }
    (result, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_root(label: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("cinder_ws_{label}_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn jail_blocks_parent_traversal_and_absolute_escape() {
        let root = make_temp_root("traversal");
        let ws = Workspace::new(root.clone(), 256).unwrap();

        assert!(ws.resolve_jailed_path("../secret.txt", true).is_err());
        assert!(ws.resolve_jailed_path("sub/../../outside.rs", true).is_err());
        assert!(ws.resolve_jailed_path("/etc/passwd", false).is_err());
        assert!(ws.resolve_jailed_path("ok/new_file.rs", true).is_ok());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn jail_allows_valid_file_and_reads_context() {
        let root = make_temp_root("valid");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/lib.rs"), "pub fn hi() -> u8 { 42 }\n").unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        let attached = ws.read_file_for_context("src/lib.rs").unwrap();
        assert_eq!(attached.rel_path, "src/lib.rs");
        assert!(attached.content.contains("42"));
        assert!(attached.approx_tokens > 0);

        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn jail_blocks_symlink_escape() {
        use std::os::unix::fs::symlink;

        let root = make_temp_root("symlink_root");
        let outside = make_temp_root("symlink_outside");
        let outside_file = outside.join("secret.txt");
        fs::write(&outside_file, "top-secret").unwrap();
        symlink(&outside_file, root.join("escape_link.txt")).unwrap();
        symlink(&outside, root.join("escape_dir")).unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        assert!(ws.resolve_jailed_path("escape_link.txt", false).is_err());
        assert!(ws.resolve_jailed_path("escape_dir/new.txt", true).is_err());

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(outside);
    }

    #[cfg(unix)]
    #[test]
    fn unix_nofollow_blocks_symlink_read_create_and_modify() {
        use std::os::unix::fs::symlink;

        let root = make_temp_root("nofollow_root");
        let outside = make_temp_root("nofollow_outside");
        let outside_file = outside.join("target.txt");
        fs::write(&outside_file, "untouched").unwrap();
        symlink(&outside_file, root.join("link.txt")).unwrap();
        symlink(&outside, root.join("link_dir")).unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        assert!(ws.read_file_jailed_nofollow("link.txt", None).is_err());
        assert!(ws.read_file_jailed_nofollow("link_dir/target.txt", None).is_err());
        assert!(ws.create_file_exclusive_jailed("link.txt", b"overwrite").is_err());
        assert!(ws.create_file_exclusive_jailed("link_dir/new.txt", b"escape").is_err());
        assert!(ws.atomic_write_jailed("link.txt", b"pwn", None, false).is_err());
        assert!(ws.atomic_write_jailed("link_dir/target.txt", b"pwn", None, false).is_err());
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "untouched");
        assert!(!outside.join("new.txt").exists());

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(outside);
    }

    #[cfg(unix)]
    #[test]
    fn unix_atomic_write_verifies_hash_and_preserves_mode() {
        use std::os::unix::fs::PermissionsExt;

        let root = make_temp_root("atomic");
        let file_path = root.join("run.sh");
        fs::write(&file_path, "echo v1\n").unwrap();
        fs::set_permissions(&file_path, fs::Permissions::from_mode(0o750)).unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        let initial_hash = fnv1a_bytes(b"echo v1\n");

        // Wrong hash aborts without mutating content.
        assert!(ws.atomic_write_jailed("run.sh", b"echo bad\n", Some(initial_hash ^ 1), false).is_err());
        assert_eq!(fs::read_to_string(&file_path).unwrap(), "echo v1\n");

        // Matching hash updates atomically and preserves file mode.
        let (_, _, prev) = ws
            .atomic_write_jailed("run.sh", b"echo v2\n", Some(initial_hash), false)
            .unwrap();
        assert_eq!(prev.as_deref(), Some(&b"echo v1\n"[..]));
        assert_eq!(fs::read_to_string(&file_path).unwrap(), "echo v2\n");
        let mode = fs::metadata(&file_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o750);

        // No stray temp files remain.
        let entries: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["run.sh".to_string()]);

        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn unix_remove_verified_rejects_symlink_and_drift() {
        use std::os::unix::fs::symlink;

        let root = make_temp_root("rm_verified");
        let outside = make_temp_root("rm_outside");
        let outside_file = outside.join("keep.txt");
        fs::write(&outside_file, "safe").unwrap();
        symlink(&outside_file, root.join("sym.txt")).unwrap();

        let created = root.join("gen.rs");
        fs::write(&created, "v1").unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        let keep_hash = fnv1a_bytes(b"safe");
        assert!(ws.remove_file_jailed_verified("sym.txt", keep_hash).is_err());
        assert!(outside_file.exists());

        assert!(ws.remove_file_jailed_verified("gen.rs", fnv1a_bytes(b"wrong")).is_err());
        assert!(created.exists());

        assert!(ws.remove_file_jailed_verified("gen.rs", fnv1a_bytes(b"v1")).unwrap());
        assert!(!created.exists());

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(outside);
    }

    #[test]
    fn grep_finds_matches_and_skips_binary() {
        let root = make_temp_root("grep");
        fs::write(root.join("hello.rs"), "fn main() { println!(\"cinder\"); }\n").unwrap();
        fs::write(root.join("bin.dat"), b"\x00\x01cinder\x02").unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        let hits = ws.grep("CINDER", 20).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].rel_path, "hello.rs");
        assert_eq!(hits[0].line_number, 1);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn detects_stale_attached_file_on_disk() {
        let root = make_temp_root("stale");
        let path = root.join("note.txt");
        fs::write(&path, "version one\n").unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        let attached = ws.read_file_for_context("note.txt").unwrap();
        assert!(!ws.check_attached_stale(&attached));

        fs::write(&path, "version two modified\n").unwrap();
        assert!(ws.check_attached_stale(&attached));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn detects_secret_filenames_and_patterns_and_redacts() {
        assert!(detect_secret_filename(".env"));
        assert!(detect_secret_filename("config/.env.local"));
        assert!(detect_secret_filename("keys/server.pem"));
        assert!(detect_secret_filename("id_ed25519"));
        assert!(!detect_secret_filename(".env.example"));
        assert!(!detect_secret_filename("src/main.rs"));

        let sample = "APP_NAME=cinder\nMY_SECRET_KEY=supersecretvalue123\nTOKEN=ghp_1234567890abcdefghij\n";
        let findings = detect_secret_patterns(sample);
        assert!(findings.len() >= 2);
        let (redacted, count) = redact_secrets(sample);
        assert!(count >= 2);
        assert!(redacted.contains("APP_NAME=cinder"));
        assert!(redacted.contains("[REDACTED_BY_CINDER]"));
        assert!(!redacted.contains("supersecretvalue123"));
        assert!(!redacted.contains("ghp_1234567890abcdefghij"));
    }

    #[test]
    fn detects_and_redacts_json_and_yaml_credentials() {
        let sample =
            "{\"password\": \"json-secret-value-123\"}\napi_key: yaml-secret-value-123\n";
        let findings = detect_secret_patterns(sample);
        assert_eq!(findings.len(), 2);

        let (redacted, count) = redact_secrets(sample);
        assert_eq!(count, 2);
        assert!(!redacted.contains("json-secret-value-123"));
        assert!(!redacted.contains("yaml-secret-value-123"));
    }

    #[test]
    fn detects_modern_token_formats_without_flagging_normal_code() {
        // Slack app-level token (xoxb/xoxp already covered by the prefix table).
        let slack = "SLACK_APP_TOKEN=xapp-1-A0123456789-abcdef0123456789ABCDEFghij";
        assert_eq!(line_secret_kind(slack), Some("Slack app token"));

        // npm granular access token: npm_ followed by a compact alnum body.
        let npm = format!("//registry.npmjs.org/:_authToken=npm_{}", "a".repeat(36));
        assert_eq!(line_secret_kind(&npm), Some("npm token"));

        // PyPI token: pypi- followed by a long compact base64-ish body.
        let pypi = format!("password = pypi-{}", "AgEIcHlwaS5vcmc".repeat(6));
        assert_eq!(line_secret_kind(&pypi), Some("PyPI token"));

        // Discord token: first segment is base64url of the numeric snowflake.
        let discord = format!(
            "DISCORD_TOKEN=\"MTIzNDU2Nzg5MDEyMzQ1Njc4.AbCdEf123456_abcdef.{}\"",
            "Z".repeat(27)
        );
        assert_eq!(line_secret_kind(&discord), Some("Discord token"));
        let findings = detect_secret_patterns(&discord);
        assert!(findings.iter().any(|f| f.kind == "Discord token"));
        let (redacted, count) = redact_secrets(&discord);
        assert!(count >= 1);
        assert!(!redacted.contains("MTIzNDU2Nzg5MDEyMzQ1Njc4"));

        // Modern GitHub token prefixes.
        assert_eq!(
            line_secret_kind(&format!("GITHUB_TOKEN=ghu_{}", "a".repeat(36))),
            Some("GitHub user token")
        );

        // --- Benign lines must never be flagged ---
        let benign = [
            "let npm_config_cache = \"/tmp/cache\";",
            "pip install pypi-simple",
            "version = \"1.2.3\"",
            "const jwt = \"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\";",
            "Slack tokens look like xoxb-... in the docs",
            "obj.method().field",
            "DISCORD_EPOCH = 1420070400000;",
            "see https://pypi.org/project/requests/",
            "npm install --save-dev typescript",
            "pypi-some-very-long-lowercase-package-name-for-indexing",
        ];
        for line in benign {
            assert_eq!(line_secret_kind(line), None, "false positive on: {line}");
        }
    }

    #[test]
    fn redact_secrets_handles_pgp_blocks_and_unclosed_key_header_cap() {
        let pgp = "before=1\n-----BEGIN PGP PRIVATE KEY BLOCK-----\nsecretbodyline1\nsecretbodyline2\n-----END PGP PRIVATE KEY BLOCK-----\nafter=2\n";
        let (redacted_pgp, count_pgp) = redact_secrets(pgp);
        assert_eq!(count_pgp, 1);
        assert!(!redacted_pgp.contains("secretbodyline1"));
        assert!(!redacted_pgp.contains("secretbodyline2"));
        assert!(redacted_pgp.contains("before=1"));
        assert!(redacted_pgp.contains("after=2"));

        let mut unclosed = String::from("-----BEGIN PRIVATE KEY-----\n");
        for i in 0..130 {
            unclosed.push_str(&format!("doc_line_{i}=normal\n"));
        }
        unclosed.push_str("API_SECRET_KEY=supersecretvalue123\n");
        let (redacted_unclosed, count_unclosed) = redact_secrets(&unclosed);
        assert!(count_unclosed >= 2);
        assert!(redacted_unclosed.contains("unclosed private-key header"));
        assert!(redacted_unclosed.contains("doc_line_125=normal"));
        assert!(!redacted_unclosed.contains("supersecretvalue123"));
    }

    #[test]
    fn project_memory_enforces_byte_cap_secret_redaction_and_create_new() {
        let root = make_temp_root("memory");
        let ws = Workspace::new(root.clone(), 256).unwrap();

        // Missing file returns unloaded state without error.
        let missing = ws.load_project_memory(8192);
        assert!(!missing.loaded);
        assert!(missing.blocked_reason.is_none());

        // create_project_memory_template uses create_new and refuses overwrite.
        let rel = ws.create_project_memory_template().unwrap();
        assert_eq!(rel, PROJECT_MEMORY_REL_PATH);
        assert!(ws.create_project_memory_template().is_err());

        // Secret auto-redaction + UTF-8-safe byte cap truncation.
        let mem_path = root.join(PROJECT_MEMORY_REL_PATH);
        let mut content = String::from("# Memory\nAPI_SECRET_KEY=topsecretvalue999\nTOKEN=ghp_1234567890abcdefghij\n");
        content.push_str(&"é".repeat(300));
        fs::write(&mem_path, &content).unwrap();

        let state = ws.load_project_memory(256);
        assert!(state.loaded);
        assert!(state.truncated);
        assert!(state.content.len() <= 256);
        assert!(state.redacted_count >= 2);
        assert!(!state.content.contains("topsecretvalue999"));
        assert!(!state.content.contains("ghp_1234567890abcdefghij"));
        assert!(state.content.contains("[REDACTED_BY_CINDER]"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn auto_context_ranks_relevant_files_and_skips_secrets_and_binary() {
        let root = make_temp_root("suggest");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("src/auth.rs"),
            "pub fn verify_token(token: &str) -> bool { !token.is_empty() }\npub struct AuthSession;\n",
        )
        .unwrap();
        fs::write(
            root.join("src/notes.md"),
            "Random notes mentioning token once without any auth definitions.\n",
        )
        .unwrap();
        fs::write(
            root.join("src/unrelated.rs"),
            "pub fn render_chart() -> usize { 7 }\n",
        )
        .unwrap();
        fs::write(root.join(".env"), "auth=secretvalue12345 token=abc\n").unwrap();
        fs::write(root.join("blob.bin"), b"\x00auth token verify_token").unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        let hits = ws.suggest_files("fix auth verify_token", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].rel_path, "src/auth.rs");
        assert!(hits.iter().all(|h| h.rel_path != ".env"));
        assert!(hits.iter().all(|h| h.rel_path != "blob.bin"));
        assert!(hits.iter().all(|h| h.rel_path != "src/unrelated.rs"));
        if hits.len() >= 2 {
            assert!(hits[0].score > hits[1].score);
        }

        // Pre-score cap still finds exact filename match when limited to 1 content read.
        let capped = ws.suggest_files_capped("auth", 5, 1);
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].rel_path, "src/auth.rs");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn remove_verified_handles_absent_file_and_hash_mismatch() {
        let root = make_temp_root("rm_mismatch");
        let target = root.join("created.txt");
        fs::write(&target, "original").unwrap();

        let ws = Workspace::new(root.clone(), 256).unwrap();
        assert!(!ws.remove_file_jailed_verified("missing.txt", 0).unwrap());
        assert!(ws.remove_file_jailed_verified("created.txt", fnv1a_bytes(b"tampered")).is_err());
        assert!(target.exists());
        assert!(ws.remove_file_jailed_verified("created.txt", fnv1a_bytes(b"original")).unwrap());
        assert!(!target.exists());

        let _ = fs::remove_dir_all(root);
    }
}
