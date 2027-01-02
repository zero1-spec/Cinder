use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use similar::{ChangeTag, TextDiff};

use crate::workspace::{fnv1a_bytes, Workspace};

static CHECKPOINT_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkMode {
    #[default]
    Chat,
    Read,
    Edit,
}

impl WorkMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            WorkMode::Chat => "chat",
            WorkMode::Read => "read",
            WorkMode::Edit => "edit",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "chat" => Some(WorkMode::Chat),
            "read" => Some(WorkMode::Read),
            "edit" => Some(WorkMode::Edit),
            _ => None,
        }
    }
}

pub const EDIT_SYSTEM_INSTRUCTION: &str = r#"You are in SAFE EDIT MODE inside a local coding workspace.
Do NOT output JSON tool calls or run shell commands.
When proposing file edits, use ONLY these exact block formats:

To modify an existing file (SEARCH must match uniquely and verbatim):
FILE: relative/path/to/file.rs
<<<<<<< SEARCH
exact existing lines
=======
replacement lines
>>>>>>> REPLACE

To create a new file (refuses to overwrite existing files):
CREATE: relative/path/to/new_file.rs
<<<<<<< NEW
full file contents
>>>>>>> END

Every edit is shown as a unified diff and requires explicit user confirmation before writing."#;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditBlockKind {
    SearchReplace { search: String, replace: String },
    CreateFile { content: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditBlock {
    pub path: String,
    pub kind: EditBlockKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffLineKind {
    Header,
    Context,
    Add,
    Remove,
}

#[derive(Debug, Clone)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct DiffProposal {
    pub rel_path: String,
    pub action: String,
    pub diff_lines: Vec<DiffLine>,
    pub new_content: Option<String>,
    pub base_hash: Option<u64>,
    pub error: Option<String>,
    pub note: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UndoEntry {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub previous: Option<Vec<u8>>,
    pub written_hash: u64,
}

/// Parse SEARCH/REPLACE and CREATE/NEW edit blocks from plain assistant Markdown.
/// Works identically with any local GGUF model (no native JSON tool-calling required).
pub fn parse_edit_blocks(text: &str) -> Vec<EditBlock> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();

        if let Some(rest) = trimmed.strip_prefix("FILE:") {
            let path = clean_header_path(rest);
            let mut j = i + 1;
            // Allow an optional blank line or code fence between FILE: and <<<<<<< SEARCH
            while j < lines.len()
                && (lines[j].trim().is_empty() || lines[j].trim().starts_with("```"))
            {
                j += 1;
            }
            if j < lines.len() && lines[j].trim() == "<<<<<<< SEARCH" && !path.is_empty() {
                j += 1;
                let mut search_lines = Vec::new();
                while j < lines.len() && lines[j].trim() != "=======" {
                    search_lines.push(lines[j]);
                    j += 1;
                }
                if j < lines.len() && lines[j].trim() == "=======" {
                    j += 1;
                    let mut replace_lines = Vec::new();
                    while j < lines.len() && lines[j].trim() != ">>>>>>> REPLACE" {
                        replace_lines.push(lines[j]);
                        j += 1;
                    }
                    if j < lines.len() && lines[j].trim() == ">>>>>>> REPLACE" {
                        blocks.push(EditBlock {
                            path,
                            kind: EditBlockKind::SearchReplace {
                                search: search_lines.join("\n"),
                                replace: replace_lines.join("\n"),
                            },
                        });
                        i = j + 1;
                        continue;
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("CREATE:") {
            let path = clean_header_path(rest);
            let mut j = i + 1;
            while j < lines.len()
                && (lines[j].trim().is_empty() || lines[j].trim().starts_with("```"))
            {
                j += 1;
            }
            if j < lines.len() && lines[j].trim() == "<<<<<<< NEW" && !path.is_empty() {
                j += 1;
                let mut content_lines = Vec::new();
                while j < lines.len() && lines[j].trim() != ">>>>>>> END" {
                    content_lines.push(lines[j]);
                    j += 1;
                }
                if j < lines.len() && lines[j].trim() == ">>>>>>> END" {
                    let mut content = content_lines.join("\n");
                    if !content.is_empty() && !content.ends_with('\n') {
                        content.push('\n');
                    }
                    blocks.push(EditBlock {
                        path,
                        kind: EditBlockKind::CreateFile { content },
                    });
                    i = j + 1;
                    continue;
                }
            }
        }

        i += 1;
    }

    blocks
}

fn clean_header_path(raw: &str) -> String {
    raw.trim()
        .trim_matches('`')
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string()
}

pub fn prepare_proposals(workspace: &Workspace, blocks: &[EditBlock]) -> Vec<DiffProposal> {
    let mut staged: HashMap<String, (String, u64)> = HashMap::new();
    blocks
        .iter()
        .map(|b| prepare_single_proposal_chained(workspace, b, &mut staged))
        .collect()
}

fn prepare_single_proposal_chained(
    workspace: &Workspace,
    block: &EditBlock,
    staged: &mut HashMap<String, (String, u64)>,
) -> DiffProposal {
    match &block.kind {
        EditBlockKind::SearchReplace { search, replace } => {
            let rel_candidate = match workspace.resolve_jailed_path(&block.path, true) {
                Ok(p) => workspace.relative_display(&p),
                Err(err) => {
                    return DiffProposal {
                        rel_path: block.path.clone(),
                        action: "BLOCKED".to_string(),
                        diff_lines: Vec::new(),
                        new_content: None,
                        base_hash: None,
                        error: Some(err.to_string()),
                        note: None,
                    };
                }
            };

            let (old, base_hash, rel) = if let Some((staged_text, staged_hash)) =
                staged.get(&rel_candidate)
            {
                (staged_text.clone(), *staged_hash, rel_candidate)
            } else {
                let (old_bytes, _, rel) =
                    match workspace.read_file_jailed_nofollow(&block.path, None) {
                        Ok(data) => data,
                        Err(err) => {
                            return DiffProposal {
                                rel_path: block.path.clone(),
                                action: "BLOCKED".to_string(),
                                diff_lines: Vec::new(),
                                new_content: None,
                                base_hash: None,
                                error: Some(err.to_string()),
                                note: None,
                            };
                        }
                    };
                let base_hash = fnv1a_bytes(&old_bytes);
                let old = match String::from_utf8(old_bytes) {
                    Ok(s) => s,
                    Err(_) => {
                        return DiffProposal {
                            rel_path: rel,
                            action: "ERROR".to_string(),
                            diff_lines: Vec::new(),
                            new_content: None,
                            base_hash: None,
                            error: Some("File is not valid UTF-8 text.".to_string()),
                            note: None,
                        };
                    }
                };
                (old, base_hash, rel)
            };

            let prop = prepare_search_replace_against_text(&rel, &old, base_hash, search, replace);
            if prop.error.is_none() {
                if let Some(new_content) = &prop.new_content {
                    staged.insert(
                        rel,
                        (new_content.clone(), fnv1a_bytes(new_content.as_bytes())),
                    );
                }
            }
            prop
        }
        EditBlockKind::CreateFile { content } => {
            let resolved = match workspace.resolve_jailed_path(&block.path, true) {
                Ok(p) => p,
                Err(err) => {
                    return DiffProposal {
                        rel_path: block.path.clone(),
                        action: "BLOCKED".to_string(),
                        diff_lines: Vec::new(),
                        new_content: None,
                        base_hash: None,
                        error: Some(err.to_string()),
                        note: None,
                    };
                }
            };
            let rel = workspace.relative_display(&resolved);
            if resolved.exists() || staged.contains_key(&rel) {
                return DiffProposal {
                    rel_path: rel,
                    action: "EXISTS".to_string(),
                    diff_lines: Vec::new(),
                    new_content: None,
                    base_hash: None,
                    error: Some(
                        "Refusing silent overwrite: target file already exists. Use SEARCH/REPLACE."
                            .to_string(),
                    ),
                    note: None,
                };
            }
            let diff_lines = build_unified_diff_lines(&rel, "", content);
            staged.insert(
                rel.clone(),
                (content.clone(), fnv1a_bytes(content.as_bytes())),
            );
            DiffProposal {
                rel_path: rel,
                action: "CREATE".to_string(),
                diff_lines,
                new_content: Some(content.clone()),
                base_hash: None,
                error: None,
                note: None,
            }
        }
    }
}

fn prepare_search_replace_against_text(
    rel: &str,
    old: &str,
    base_hash: u64,
    search: &str,
    replace: &str,
) -> DiffProposal {
    if search.is_empty() {
        return DiffProposal {
            rel_path: rel.to_string(),
            action: "ERROR".to_string(),
            diff_lines: Vec::new(),
            new_content: None,
            base_hash: Some(base_hash),
            error: Some("SEARCH block is empty — refusing ambiguous edit.".to_string()),
            note: None,
        };
    }

    let uses_crlf = old.contains("\r\n");
    let normalized_old = old.replace("\r\n", "\n");
    let normalized_search = search.replace("\r\n", "\n");
    let normalized_replace = replace.replace("\r\n", "\n");

    let restore_line_endings = |updated_lf: String| -> String {
        if uses_crlf {
            updated_lf.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            updated_lf
        }
    };

    let count = normalized_old.matches(&normalized_search).count();
    if count == 0 {
        // Attempt a unique whitespace-normalized line match as a previewable fallback.
        if let Some((start_idx, end_idx)) =
            find_unique_whitespace_normalized_match(&normalized_old, &normalized_search)
        {
            let updated_lf =
                replace_line_span(&normalized_old, start_idx, end_idx, &normalized_replace);
            let diff_lines = build_unified_diff_lines(rel, &normalized_old, &updated_lf);
            return DiffProposal {
                rel_path: rel.to_string(),
                action: "MODIFY (WS-NORM)".to_string(),
                diff_lines,
                new_content: Some(restore_line_endings(updated_lf)),
                base_hash: Some(base_hash),
                error: None,
                note: Some(
                    "Matched after whitespace normalization — review diff carefully before pressing y."
                        .to_string(),
                ),
            };
        }

        let hint = closest_match_hint(&normalized_old, &normalized_search)
            .map(|(line_no, snippet)| format!(" Closest match at line {line_no}: `{snippet}`"))
            .unwrap_or_default();
        return DiffProposal {
            rel_path: rel.to_string(),
            action: "NO MATCH".to_string(),
            diff_lines: Vec::new(),
            new_content: None,
            base_hash: Some(base_hash),
            error: Some(format!("SEARCH block did not match file contents.{hint}")),
            note: None,
        };
    }
    if count > 1 {
        return DiffProposal {
            rel_path: rel.to_string(),
            action: "AMBIGUOUS".to_string(),
            diff_lines: Vec::new(),
            new_content: None,
            base_hash: Some(base_hash),
            error: Some(format!(
                "SEARCH block matched {count} times. Add more surrounding context lines."
            )),
            note: None,
        };
    }

    let start = normalized_old.find(&normalized_search).unwrap_or(0);
    let mut end = start + normalized_search.len();
    let starts_line = start == 0 || normalized_old[..start].ends_with('\n');
    if normalized_replace.is_empty() && starts_line && normalized_old[end..].starts_with('\n') {
        // Deleting whole lines: take the final line break too, or a blank line is left behind.
        end += 1;
    }
    let updated_lf = format!(
        "{}{normalized_replace}{}",
        &normalized_old[..start],
        &normalized_old[end..]
    );
    let diff_lines = build_unified_diff_lines(rel, &normalized_old, &updated_lf);
    DiffProposal {
        rel_path: rel.to_string(),
        action: "MODIFY".to_string(),
        diff_lines,
        new_content: Some(restore_line_endings(updated_lf)),
        base_hash: Some(base_hash),
        error: None,
        note: None,
    }
}

fn normalize_ws_line(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn find_unique_whitespace_normalized_match(file_text: &str, search: &str) -> Option<(usize, usize)> {
    let file_lines: Vec<&str> = file_text.lines().collect();
    let search_lines: Vec<&str> = search.lines().collect();
    if search_lines.is_empty() || search_lines.len() > file_lines.len() {
        return None;
    }
    let norm_search: Vec<String> = search_lines.iter().map(|l| normalize_ws_line(l)).collect();
    if norm_search.iter().all(|l| l.is_empty()) {
        return None;
    }
    let norm_file: Vec<String> = file_lines.iter().map(|l| normalize_ws_line(l)).collect();
    let win = norm_search.len();
    let mut matches = Vec::new();
    for start in 0..=(norm_file.len() - win) {
        if norm_file[start..start + win] == norm_search[..] {
            matches.push((start, start + win));
            if matches.len() > 1 {
                return None;
            }
        }
    }
    matches.into_iter().next()
}

fn replace_line_span(file_text: &str, start_idx: usize, end_idx: usize, replacement: &str) -> String {
    let had_trailing_nl = file_text.ends_with('\n');
    let mut lines: Vec<String> = file_text.lines().map(|l| l.to_string()).collect();
    let repl_lines: Vec<String> = replacement.lines().map(|l| l.to_string()).collect();
    lines.splice(start_idx..end_idx, repl_lines);
    let mut out = lines.join("\n");
    if had_trailing_nl && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

pub fn closest_match_hint(file_text: &str, search: &str) -> Option<(usize, String)> {
    let target = search
        .lines()
        .find(|l| !l.trim().is_empty())
        .map(|l| normalize_ws_line(l).to_ascii_lowercase())?;
    let target_tokens: Vec<&str> = target
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .collect();

    let mut best: Option<(usize, usize, String)> = None;
    for (idx, line) in file_text.lines().enumerate() {
        let norm = normalize_ws_line(line).to_ascii_lowercase();
        if norm.is_empty() {
            continue;
        }
        let mut score = 0usize;
        if norm == target {
            score += 100;
        } else if norm.contains(&target) || target.contains(&norm) {
            score += 40;
        }
        for tok in &target_tokens {
            if norm.contains(tok) {
                score += tok.len().min(8);
            }
        }
        if score == 0 {
            continue;
        }
        if best.as_ref().is_none_or(|(b_score, _, _)| score > *b_score) {
            let snippet: String = line.trim().chars().take(72).collect();
            best = Some((score, idx + 1, snippet));
        }
    }
    best.map(|(_, line_no, snippet)| (line_no, snippet))
}

pub fn edit_audit_log_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("cinder")
        .join("edits.log")
}

/// Append-only local audit record (timestamp, action, workspace, rel_path only).
/// Never writes file contents or secrets.
pub fn append_edit_audit_log_to(
    log_path: &Path,
    workspace_root: &Path,
    action: &str,
    rel_path: &str,
) -> Result<()> {
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(log_path)
        .with_context(|| format!("failed to open audit log {}", log_path.display()))?;
    writeln!(
        file,
        "{ts}\t{action}\t{}\t{rel_path}",
        workspace_root.display()
    )?;
    Ok(())
}

pub fn append_edit_audit_log(workspace_root: &Path, action: &str, rel_path: &str) -> Result<()> {
    append_edit_audit_log_to(&edit_audit_log_path(), workspace_root, action, rel_path)
}

fn build_unified_diff_lines(rel_path: &str, old: &str, new: &str) -> Vec<DiffLine> {
    let diff = TextDiff::from_lines(old, new);
    let mut out = vec![
        DiffLine {
            kind: DiffLineKind::Header,
            text: format!("--- a/{rel_path}"),
        },
        DiffLine {
            kind: DiffLineKind::Header,
            text: format!("+++ b/{rel_path}"),
        },
    ];

    for group in diff.grouped_ops(3) {
        if let (Some(first), Some(last)) = (group.first(), group.last()) {
            let old_start = first.old_range().start + 1;
            let old_len = last.old_range().end - first.old_range().start;
            let new_start = first.new_range().start + 1;
            let new_len = last.new_range().end - first.new_range().start;
            out.push(DiffLine {
                kind: DiffLineKind::Header,
                text: format!("@@ -{old_start},{old_len} +{new_start},{new_len} @@"),
            });
        }
        for op in group {
            for change in diff.iter_changes(&op) {
                let raw = change.value().trim_end_matches('\n');
                let (kind, prefix) = match change.tag() {
                    ChangeTag::Delete => (DiffLineKind::Remove, "-"),
                    ChangeTag::Insert => (DiffLineKind::Add, "+"),
                    ChangeTag::Equal => (DiffLineKind::Context, " "),
                };
                out.push(DiffLine {
                    kind,
                    text: format!("{prefix}{raw}"),
                });
            }
        }
    }
    out
}

/// Apply an approved proposal after re-verifying the strict workspace jail via
/// dirfd + O_NOFOLLOW traversal, fd-bound content hash drift (for MODIFY),
/// atomic renameat replacement, and O_CREAT | O_EXCL | O_NOFOLLOW (for CREATE).
pub fn apply_proposal(
    workspace: &Workspace,
    proposal: &DiffProposal,
    undo_stack: &mut Vec<UndoEntry>,
) -> Result<String> {
    if let Some(err) = &proposal.error {
        return Err(anyhow!("{err}"));
    }
    let Some(new_content) = &proposal.new_content else {
        return Err(anyhow!("Proposal has no content to write."));
    };

    let is_create = proposal.action == "CREATE";
    let new_bytes = new_content.as_bytes();
    let written_hash = fnv1a_bytes(new_bytes);

    if is_create {
        let (target, rel) = workspace.create_file_exclusive_jailed(&proposal.rel_path, new_bytes)?;
        undo_stack.push(UndoEntry {
            rel_path: rel.clone(),
            abs_path: target,
            previous: None,
            written_hash,
        });
        return Ok(format!("Created {rel}"));
    }

    // MODIFY path: verify disk content on the opened fd and atomically swap via renameat.
    let (target, rel, prev) =
        workspace.atomic_write_jailed(&proposal.rel_path, new_bytes, proposal.base_hash, false)?;

    undo_stack.push(UndoEntry {
        rel_path: rel.clone(),
        abs_path: target,
        previous: prev,
        written_hash,
    });

    Ok(format!("Updated {rel}"))
}

pub fn undo_last(workspace: &Workspace, undo_stack: &mut Vec<UndoEntry>) -> Result<String> {
    let entry = undo_stack
        .pop()
        .ok_or_else(|| anyhow!("Undo stack is empty — no applied edits to revert."))?;

    let rel = workspace.relative_display(&entry.abs_path);

    match &entry.previous {
        Some(bytes) => {
            if let Err(err) =
                workspace.atomic_write_jailed(&rel, bytes, Some(entry.written_hash), true)
            {
                let name = entry.rel_path.clone();
                undo_stack.push(entry);
                return Err(anyhow!("Aborted /undo for '{name}': {err}"));
            }
            Ok(format!("Restored {} to previous contents.", entry.rel_path))
        }
        None => match workspace.remove_file_jailed_verified(&rel, entry.written_hash) {
            Ok(false) => Ok(format!(
                "Undo noted: created file {} is already absent.",
                entry.rel_path
            )),
            Ok(true) => Ok(format!("Removed newly created file {}.", entry.rel_path)),
            Err(err) => {
                undo_stack.push(entry);
                Err(err)
            }
        },
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointFileEntry {
    pub rel_path: String,
    pub action: String,
    pub existed_before: bool,
    pub original_hex: Option<String>,
    pub original_hash: Option<u64>,
    pub written_hash: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EditCheckpoint {
    pub id: String,
    pub timestamp: u64,
    pub workspace_root: String,
    pub label: String,
    pub files: Vec<CheckpointFileEntry>,
}

#[derive(Debug, Clone)]
pub struct CheckpointSummary {
    pub id: String,
    pub timestamp: u64,
    pub file_count: usize,
    pub label: String,
    #[allow(dead_code)]
    pub path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct RollbackProposal {
    pub rel_path: String,
    pub action: String,
    pub diff_lines: Vec<DiffLine>,
    pub original_bytes: Option<Vec<u8>>,
    pub expected_hash: u64,
    pub drifted: bool,
    pub error: Option<String>,
    pub note: Option<String>,
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn hex_decode(raw: &str) -> Result<Vec<u8>> {
    let s = raw.trim();
    if s.len() % 2 != 0 {
        return Err(anyhow!("Invalid checkpoint hex payload length."));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let val = |c: u8| -> Result<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(anyhow!("Invalid hex character in checkpoint payload.")),
        }
    };
    let mut i = 0usize;
    while i < bytes.len() {
        let hi = val(bytes[i])?;
        let lo = val(bytes[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

pub fn workspace_hash(workspace_root: &Path) -> String {
    format!("{:016x}", fnv1a_bytes(workspace_root.to_string_lossy().as_bytes()))
}

pub fn checkpoints_dir_for(workspace_root: &Path) -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("cinder")
        .join("checkpoints")
        .join(workspace_hash(workspace_root))
}

pub fn format_timestamp_utc(ts: u64) -> String {
    let secs_in_day = 86_400u64;
    let days = (ts / secs_in_day) as i64;
    let tod = ts % secs_in_day;
    let hour = tod / 3600;
    let minute = (tod % 3600) / 60;
    let second = tod % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC, pure std).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}:{second:02}Z")
}

pub fn is_safe_checkpoint_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Snapshot pre-write state for a slice of approved proposals BEFORE writing to disk.
pub fn snapshot_proposals_checkpoint(
    workspace: &Workspace,
    proposals: &[DiffProposal],
    label: &str,
) -> Result<EditCheckpoint> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let seq = CHECKPOINT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let id = format!("{ts}-{pid}-{seq:04}");

    let mut files: Vec<CheckpointFileEntry> = Vec::new();
    let mut seen_idx: HashMap<String, usize> = HashMap::new();
    for prop in proposals {
        if prop.error.is_some() {
            continue;
        }
        let Some(new_content) = &prop.new_content else {
            continue;
        };
        let written_hash = fnv1a_bytes(new_content.as_bytes());
        if let Some(&idx) = seen_idx.get(&prop.rel_path) {
            if prop.action != "CREATE" {
                if let Some(expected) = prop.base_hash {
                    if files[idx].written_hash != expected {
                        return Err(anyhow!(
                            "Aborted checkpoint snapshot: '{}' changed between chained proposals.",
                            prop.rel_path
                        ));
                    }
                }
            }
            files[idx].written_hash = written_hash;
            continue;
        }

        if prop.action == "CREATE" {
            seen_idx.insert(prop.rel_path.clone(), files.len());
            files.push(CheckpointFileEntry {
                rel_path: prop.rel_path.clone(),
                action: "CREATE".to_string(),
                existed_before: false,
                original_hex: None,
                original_hash: None,
                written_hash,
            });
        } else {
            let (orig_bytes, _, rel) = workspace
                .read_file_jailed_nofollow(&prop.rel_path, Some(workspace.max_file_bytes()))
                .map_err(|err| {
                    anyhow!(
                        "Aborted checkpoint snapshot (size/read guard for '{}'): {err}",
                        prop.rel_path
                    )
                })?;
            let orig_hash = fnv1a_bytes(&orig_bytes);
            if let Some(expected) = prop.base_hash {
                if orig_hash != expected {
                    return Err(anyhow!(
                        "Aborted checkpoint snapshot: '{rel}' changed on disk since diff preview."
                    ));
                }
            }
            seen_idx.insert(rel.clone(), files.len());
            files.push(CheckpointFileEntry {
                rel_path: rel,
                action: "MODIFY".to_string(),
                existed_before: true,
                original_hex: Some(hex_encode(&orig_bytes)),
                original_hash: Some(orig_hash),
                written_hash,
            });
        }
    }

    if files.is_empty() {
        return Err(anyhow!("No valid proposals to checkpoint."));
    }

    Ok(EditCheckpoint {
        id,
        timestamp: ts,
        workspace_root: workspace.root().to_string_lossy().into_owned(),
        label: label.to_string(),
        files,
    })
}

pub fn filter_checkpoint_for_succeeded(
    orig: &EditCheckpoint,
    succeeded: &[DiffProposal],
) -> Option<EditCheckpoint> {
    let orig_map: HashMap<&str, &CheckpointFileEntry> =
        orig.files.iter().map(|e| (e.rel_path.as_str(), e)).collect();
    let mut files: Vec<CheckpointFileEntry> = Vec::new();
    let mut out_idx: HashMap<String, usize> = HashMap::new();

    for prop in succeeded {
        let Some(new_content) = &prop.new_content else {
            continue;
        };
        let written_hash = fnv1a_bytes(new_content.as_bytes());
        if let Some(&idx) = out_idx.get(&prop.rel_path) {
            files[idx].written_hash = written_hash;
            continue;
        }
        if let Some(entry) = orig_map.get(prop.rel_path.as_str()) {
            let mut cloned = (*entry).clone();
            cloned.written_hash = written_hash;
            out_idx.insert(cloned.rel_path.clone(), files.len());
            files.push(cloned);
        }
    }

    if files.is_empty() {
        None
    } else {
        Some(EditCheckpoint {
            id: orig.id.clone(),
            timestamp: orig.timestamp,
            workspace_root: orig.workspace_root.clone(),
            label: format!("{} (partial: {} files)", orig.label, files.len()),
            files,
        })
    }
}

pub fn save_checkpoint_to(
    dir: &Path,
    checkpoint: &EditCheckpoint,
    max_count: usize,
) -> Result<PathBuf> {
    if !is_safe_checkpoint_id(&checkpoint.id) {
        return Err(anyhow!("Invalid checkpoint ID."));
    }
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create checkpoint dir {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }

    let path = dir.join(format!("checkpoint-{}.json", checkpoint.id));
    let payload = serde_json::to_vec_pretty(checkpoint)?;
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = opts
        .open(&path)
        .with_context(|| format!("failed to create checkpoint {}", path.display()))?;
    file.write_all(&payload)
        .and_then(|()| file.sync_all())
        .with_context(|| format!("failed to write checkpoint {}", path.display()))?;

    let _ = prune_checkpoints_in(dir, max_count.max(1));
    Ok(path)
}

pub fn rewrite_checkpoint_file_to(path: &Path, checkpoint: &EditCheckpoint) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let payload = serde_json::to_vec_pretty(checkpoint)?;
    let seq = CHECKPOINT_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".checkpoint.tmp.{}.{seq}", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = opts
        .open(&tmp_path)
        .with_context(|| format!("failed to create temp checkpoint {}", tmp_path.display()))?;
    if let Err(err) = file.write_all(&payload).and_then(|()| file.sync_all()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("failed to write temp checkpoint {}", tmp_path.display()));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("failed to finalize checkpoint {}", path.display()));
    }
    Ok(())
}

pub fn prune_checkpoints_in(dir: &Path, max_count: usize) -> Result<usize> {
    let mut list = list_checkpoints_in(dir)?;
    let keep = max_count.max(1);
    if list.len() <= keep {
        return Ok(0);
    }
    let mut removed = 0usize;
    for old in list.drain(keep..) {
        if fs::remove_file(&old.path).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

pub fn list_checkpoints_in(dir: &Path) -> Result<Vec<CheckpointSummary>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !(fname.starts_with("checkpoint-") && fname.ends_with(".json")) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(cp) = serde_json::from_str::<EditCheckpoint>(&raw) else {
            continue;
        };
        out.push(CheckpointSummary {
            id: cp.id,
            timestamp: cp.timestamp,
            file_count: cp.files.len(),
            label: cp.label,
            path,
        });
    }
    out.sort_by(|a, b| b.timestamp.cmp(&a.timestamp).then_with(|| b.id.cmp(&a.id)));
    Ok(out)
}

pub fn load_checkpoint_from(dir: &Path, id: &str) -> Result<EditCheckpoint> {
    let trimmed = id.trim();
    if !is_safe_checkpoint_id(trimmed) {
        return Err(anyhow!("Invalid checkpoint id: '{trimmed}'"));
    }
    let path = dir.join(format!("checkpoint-{trimmed}.json"));
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("Checkpoint '{trimmed}' not found."))?;
    let cp: EditCheckpoint = serde_json::from_str(&raw)
        .with_context(|| format!("Corrupted checkpoint file: {}", path.display()))?;
    Ok(cp)
}

pub fn delete_checkpoint_file(path: &Path) {
    let _ = fs::remove_file(path);
}

pub fn prepare_rollback_proposals(
    workspace: &Workspace,
    checkpoint: &EditCheckpoint,
) -> Vec<RollbackProposal> {
    let mut proposals = Vec::new();
    for entry in checkpoint.files.iter().rev() {
        let cur_read = workspace.read_file_jailed_nofollow(&entry.rel_path, None);
        if entry.existed_before {
            let orig_bytes = match entry.original_hex.as_deref().map(hex_decode) {
                Some(Ok(b)) => b,
                _ => {
                    proposals.push(RollbackProposal {
                        rel_path: entry.rel_path.clone(),
                        action: "ERROR".to_string(),
                        diff_lines: Vec::new(),
                        original_bytes: None,
                        expected_hash: entry.written_hash,
                        drifted: false,
                        error: Some("Corrupted original bytes in checkpoint.".to_string()),
                        note: None,
                    });
                    continue;
                }
            };
            let (cur_bytes, cur_hash) = match cur_read {
                Ok((bytes, _, _)) => {
                    let h = fnv1a_bytes(&bytes);
                    (bytes, h)
                }
                Err(_) => (Vec::new(), fnv1a_bytes(&[])),
            };
            let drifted = cur_hash != entry.written_hash;
            let cur_text = String::from_utf8_lossy(&cur_bytes);
            let orig_text = String::from_utf8_lossy(&orig_bytes);
            let diff_lines = build_unified_diff_lines(&entry.rel_path, &cur_text, &orig_text);
            proposals.push(RollbackProposal {
                rel_path: entry.rel_path.clone(),
                action: if drifted { "RESTORE (DRIFT)" } else { "RESTORE" }.to_string(),
                diff_lines,
                original_bytes: Some(orig_bytes),
                expected_hash: cur_hash,
                drifted,
                error: None,
                note: if drifted {
                    Some(
                        "File changed on disk after this checkpoint. Confirm [y] only if you intend to overwrite current disk contents."
                            .to_string(),
                    )
                } else {
                    None
                },
            });
        } else {
            let (exists, cur_bytes, cur_hash) = match cur_read {
                Ok((bytes, _, _)) => {
                    let h = fnv1a_bytes(&bytes);
                    (true, bytes, h)
                }
                Err(_) => (false, Vec::new(), 0),
            };
            if !exists {
                proposals.push(RollbackProposal {
                    rel_path: entry.rel_path.clone(),
                    action: "ABSENT".to_string(),
                    diff_lines: Vec::new(),
                    original_bytes: None,
                    expected_hash: entry.written_hash,
                    drifted: false,
                    error: Some("Created file is already absent on disk.".to_string()),
                    note: None,
                });
                continue;
            }
            let drifted = cur_hash != entry.written_hash;
            let cur_text = String::from_utf8_lossy(&cur_bytes);
            let diff_lines = build_unified_diff_lines(&entry.rel_path, &cur_text, "");
            proposals.push(RollbackProposal {
                rel_path: entry.rel_path.clone(),
                action: if drifted { "REMOVE (DRIFT)" } else { "REMOVE" }.to_string(),
                diff_lines,
                original_bytes: None,
                expected_hash: entry.written_hash,
                drifted,
                error: if drifted {
                    Some(
                        "Created file was modified externally after checkpoint — refusing automatic deletion."
                            .to_string(),
                    )
                } else {
                    None
                },
                note: None,
            });
        }
    }
    proposals
}

pub fn apply_rollback_entry(
    workspace: &Workspace,
    proposal: &RollbackProposal,
) -> Result<String> {
    if let Some(err) = &proposal.error {
        return Err(anyhow!("{err}"));
    }
    match &proposal.original_bytes {
        Some(bytes) => {
            let (_, rel, _) = workspace.atomic_write_jailed(
                &proposal.rel_path,
                bytes,
                Some(proposal.expected_hash),
                true,
            )?;
            Ok(format!("Rolled back {rel} from checkpoint."))
        }
        None => match workspace.remove_file_jailed_verified(&proposal.rel_path, proposal.expected_hash) {
            Ok(true) => Ok(format!("Removed created file {} (rollback).", proposal.rel_path)),
            Ok(false) => Ok(format!(
                "Rollback noted: {} was already absent.",
                proposal.rel_path
            )),
            Err(err) => Err(err),
        },
    }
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
        let dir = std::env::temp_dir().join(format!("cinder_edit_{label}_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_search_replace_and_create_blocks() {
        let reply = r#"Sure, here is the fix:

FILE: `src/main.rs`
<<<<<<< SEARCH
let x = 1;
=======
let x = 2;
>>>>>>> REPLACE

CREATE: src/helper.rs
<<<<<<< NEW
pub fn ok() -> bool { true }
>>>>>>> END
"#;
        let blocks = parse_edit_blocks(reply);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].path, "src/main.rs");
        assert!(matches!(blocks[0].kind, EditBlockKind::SearchReplace { .. }));
        assert_eq!(blocks[1].path, "src/helper.rs");
        assert!(matches!(blocks[1].kind, EditBlockKind::CreateFile { .. }));
    }

    #[test]
    fn deleting_lines_leaves_no_blank_line() {
        let updated = |old: &str, search: &str, replace: &str| {
            prepare_search_replace_against_text("a.rs", old, 0, search, replace)
                .new_content
                .unwrap()
        };
        assert_eq!(updated("a\nb\nc\n", "b", ""), "a\nc\n");
        assert_eq!(updated("a\nb\nc\n", "a\nb", ""), "c\n");
        assert_eq!(updated("a\r\nb\r\nc\r\n", "b", ""), "a\r\nc\r\n");
        // Removing part of a line must not join it with the next one.
        assert_eq!(updated("let a = 1; // x\nc\n", " // x", ""), "let a = 1;\nc\n");
        assert_eq!(updated("a\nb\nc\n", "b", "B"), "a\nB\nc\n");
    }

    #[test]
    fn applies_unique_edit_and_undoes_cleanly() {
        let root = make_temp_root("apply_undo");
        fs::write(root.join("a.rs"), "fn main() {\n    let v = 1;\n}\n").unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();

        let blocks = vec![EditBlock {
            path: "a.rs".to_string(),
            kind: EditBlockKind::SearchReplace {
                search: "let v = 1;".to_string(),
                replace: "let v = 99;".to_string(),
            },
        }];

        let proposals = prepare_proposals(&ws, &blocks);
        assert!(proposals[0].error.is_none());
        let mut undo = Vec::new();
        apply_proposal(&ws, &proposals[0], &mut undo).unwrap();
        assert!(fs::read_to_string(root.join("a.rs")).unwrap().contains("let v = 99;"));

        undo_last(&ws, &mut undo).unwrap();
        assert!(fs::read_to_string(root.join("a.rs")).unwrap().contains("let v = 1;"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_ambiguous_missing_overwrite_and_escape() {
        let root = make_temp_root("guards");
        fs::write(root.join("dup.rs"), "x\nx\n").unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();

        let blocks = vec![
            EditBlock {
                path: "dup.rs".to_string(),
                kind: EditBlockKind::SearchReplace {
                    search: "x".to_string(),
                    replace: "y".to_string(),
                },
            },
            EditBlock {
                path: "dup.rs".to_string(),
                kind: EditBlockKind::SearchReplace {
                    search: "missing".to_string(),
                    replace: "z".to_string(),
                },
            },
            EditBlock {
                path: "dup.rs".to_string(),
                kind: EditBlockKind::CreateFile {
                    content: "overwrite".to_string(),
                },
            },
            EditBlock {
                path: "../escape.rs".to_string(),
                kind: EditBlockKind::CreateFile {
                    content: "nope".to_string(),
                },
            },
        ];

        let props = prepare_proposals(&ws, &blocks);
        assert_eq!(props[0].action, "AMBIGUOUS");
        assert_eq!(props[1].action, "NO MATCH");
        assert_eq!(props[2].action, "EXISTS");
        assert_eq!(props[3].action, "BLOCKED");
        assert_eq!(fs::read_to_string(root.join("dup.rs")).unwrap(), "x\nx\n");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn aborts_modify_when_file_drifts_and_create_when_file_appears() {
        let root = make_temp_root("drift");
        fs::write(root.join("m.rs"), "let a = 1;\n").unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();

        let blocks = vec![
            EditBlock {
                path: "m.rs".to_string(),
                kind: EditBlockKind::SearchReplace {
                    search: "let a = 1;".to_string(),
                    replace: "let a = 2;".to_string(),
                },
            },
            EditBlock {
                path: "new_one.rs".to_string(),
                kind: EditBlockKind::CreateFile {
                    content: "from model\n".to_string(),
                },
            },
        ];

        let props = prepare_proposals(&ws, &blocks);
        assert!(props[0].error.is_none());
        assert!(props[1].error.is_none());

        // Simulate external changes after preview.
        fs::write(root.join("m.rs"), "let a = 999;\n").unwrap();
        fs::write(root.join("new_one.rs"), "user file\n").unwrap();

        let mut undo = Vec::new();
        assert!(apply_proposal(&ws, &props[0], &mut undo).is_err());
        assert!(apply_proposal(&ws, &props[1], &mut undo).is_err());
        assert_eq!(fs::read_to_string(root.join("m.rs")).unwrap(), "let a = 999;\n");
        assert_eq!(fs::read_to_string(root.join("new_one.rs")).unwrap(), "user file\n");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn provides_closest_match_hint_on_no_match() {
        let root = make_temp_root("hint");
        fs::write(
            root.join("lib.rs"),
            "pub fn compute_total(items: &[u64]) -> u64 {\n    items.iter().sum()\n}\n",
        )
        .unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();
        let blocks = vec![EditBlock {
            path: "lib.rs".to_string(),
            kind: EditBlockKind::SearchReplace {
                search: "pub fn compute_total(items: &[i32]) -> i32 {".to_string(),
                replace: "pub fn compute_total(items: &[u64]) -> u64 {".to_string(),
            },
        }];
        let props = prepare_proposals(&ws, &blocks);
        assert_eq!(props[0].action, "NO MATCH");
        let err = props[0].error.as_deref().unwrap_or("");
        assert!(err.contains("line 1"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn supports_whitespace_normalized_modify_with_hash_check() {
        let root = make_temp_root("wsnorm");
        fs::write(root.join("fmt.rs"), "fn main() {\n    let   x = 1;\n}\n").unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();
        let blocks = vec![EditBlock {
            path: "fmt.rs".to_string(),
            kind: EditBlockKind::SearchReplace {
                search: "let x = 1;".to_string(),
                replace: "    let x = 42;".to_string(),
            },
        }];
        let props = prepare_proposals(&ws, &blocks);
        assert_eq!(props[0].action, "MODIFY (WS-NORM)");
        assert!(props[0].note.is_some());
        assert!(props[0].base_hash.is_some());
        let mut undo = Vec::new();
        apply_proposal(&ws, &props[0], &mut undo).unwrap();
        assert!(fs::read_to_string(root.join("fmt.rs")).unwrap().contains("let x = 42;"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn appends_audit_log_without_contents() {
        let root = make_temp_root("audit");
        let log_path = root.join("edits.log");
        append_edit_audit_log_to(&log_path, &root, "EDIT", "src/main.rs").unwrap();
        let text = fs::read_to_string(&log_path).unwrap();
        assert!(text.contains("\tEDIT\t"));
        assert!(text.contains("src/main.rs"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn checkpoint_create_prune_and_rollback_serialization() {
        let root = make_temp_root("cp_ws");
        let cp_dir = make_temp_root("cp_store");
        fs::write(root.join("note.txt"), "original line\n").unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();

        let blocks = vec![
            EditBlock {
                path: "note.txt".to_string(),
                kind: EditBlockKind::SearchReplace {
                    search: "original line".to_string(),
                    replace: "updated line".to_string(),
                },
            },
            EditBlock {
                path: "created.rs".to_string(),
                kind: EditBlockKind::CreateFile {
                    content: "pub fn x() {}\n".to_string(),
                },
            },
        ];
        let proposals = prepare_proposals(&ws, &blocks);
        let cp = snapshot_proposals_checkpoint(&ws, &proposals, "batch test").unwrap();
        let saved_path = save_checkpoint_to(&cp_dir, &cp, 2).unwrap();
        assert!(saved_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&saved_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Apply the edits to disk
        let mut undo = Vec::new();
        for p in &proposals {
            apply_proposal(&ws, p, &mut undo).unwrap();
        }
        assert_eq!(fs::read_to_string(root.join("note.txt")).unwrap(), "updated line\n");
        assert!(root.join("created.rs").exists());

        // Add two more checkpoints to verify max-count pruning keeps only 2 newest
        let mut cp2 = cp.clone();
        cp2.id = format!("{}-2", cp.id);
        cp2.timestamp += 1;
        save_checkpoint_to(&cp_dir, &cp2, 2).unwrap();
        let mut cp3 = cp.clone();
        cp3.id = format!("{}-3", cp.id);
        cp3.timestamp += 2;
        save_checkpoint_to(&cp_dir, &cp3, 2).unwrap();

        let listed = list_checkpoints_in(&cp_dir).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, cp3.id);

        // Reload and rollback via safe jailed atomic write + verified remove
        let loaded = load_checkpoint_from(&cp_dir, &cp3.id).unwrap();
        let rb_props = prepare_rollback_proposals(&ws, &loaded);
        assert_eq!(rb_props.len(), 2);
        for rp in &rb_props {
            assert!(rp.error.is_none(), "unexpected rollback error: {:?}", rp.error);
            apply_rollback_entry(&ws, rp).unwrap();
        }
        assert_eq!(fs::read_to_string(root.join("note.txt")).unwrap(), "original line\n");
        assert!(!root.join("created.rs").exists());

        // Reject path traversal IDs
        assert!(load_checkpoint_from(&cp_dir, "../escape").is_err());

        // Hex roundtrip preserves arbitrary binary bytes
        let raw = vec![0u8, 1, 127, 128, 255];
        assert_eq!(hex_decode(&hex_encode(&raw)).unwrap(), raw);

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(cp_dir);
    }

    #[test]
    fn chains_multiple_blocks_on_same_file_and_preserves_crlf() {
        let root = make_temp_root("chain_crlf");
        fs::write(
            root.join("win.rs"),
            "fn a() { let x = 1; }\r\nfn b() { let y = 2; }\r\n",
        )
        .unwrap();
        let ws = Workspace::new(root.clone(), 256).unwrap();

        let blocks = vec![
            EditBlock {
                path: "win.rs".to_string(),
                kind: EditBlockKind::SearchReplace {
                    search: "let x = 1;".to_string(),
                    replace: "let x = 10;".to_string(),
                },
            },
            EditBlock {
                path: "win.rs".to_string(),
                kind: EditBlockKind::SearchReplace {
                    search: "let y = 2;".to_string(),
                    replace: "let y = 20;".to_string(),
                },
            },
        ];

        let props = prepare_proposals(&ws, &blocks);
        assert_eq!(props.len(), 2);
        assert!(props[0].error.is_none());
        assert!(props[1].error.is_none());
        assert_ne!(props[0].base_hash, props[1].base_hash);

        let cp = snapshot_proposals_checkpoint(&ws, &props, "multi-block").unwrap();
        assert_eq!(cp.files.len(), 1);
        assert_eq!(
            cp.files[0].original_hash,
            Some(fnv1a_bytes(
                b"fn a() { let x = 1; }\r\nfn b() { let y = 2; }\r\n"
            ))
        );

        let mut undo = Vec::new();
        for p in &props {
            apply_proposal(&ws, p, &mut undo).unwrap();
        }
        let disk = fs::read_to_string(root.join("win.rs")).unwrap();
        assert_eq!(
            disk,
            "fn a() { let x = 10; }\r\nfn b() { let y = 20; }\r\n"
        );
        assert_eq!(cp.files[0].written_hash, fnv1a_bytes(disk.as_bytes()));

        let _ = fs::remove_dir_all(root);
    }
}
