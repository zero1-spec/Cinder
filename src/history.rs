use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use rusqlite::{params, Connection};

/// Marks the system message that `/compact` stores in place of older messages.
pub const COMPACT_SUMMARY_PREFIX: &str = "[Compacted summary of ";

#[derive(Debug, Clone)]
pub struct ThreadSummary {
    pub id: i64,
    pub title: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub message_count: u32,
    pub updated_at: i64,
    pub pinned: bool,
    pub tags: String,
}

#[derive(Debug, Clone)]
pub struct StoredMessage {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub thinking: String,
    pub model: Option<String>,
    pub thinking_elapsed_ms: u64,
    pub eval_count: Option<u64>,
    pub eval_duration_ns: Option<u64>,
    pub prompt_eval_count: Option<u64>,
    pub prompt_eval_duration_ns: Option<u64>,
}

pub struct HistoryStore {
    conn: Connection,
}

impl HistoryStore {
    pub fn db_path() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("cinder")
            .join("history.db")
    }

    pub fn open() -> Result<Self> {
        let path = Self::db_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create data dir {}", parent.display()))?;
        }
        let conn = Connection::open(&path)
            .with_context(|| format!("failed to open SQLite DB at {}", path.display()))?;

        Self::init_schema(&conn)?;
        Ok(Self { conn })
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite DB")?;
        Self::init_schema(&conn)?;
        Ok(Self { conn })
    }

    fn init_schema(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS threads (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 title TEXT NOT NULL,
                 model TEXT NOT NULL,
                 system_prompt TEXT,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL,
                 pinned INTEGER NOT NULL DEFAULT 0,
                 tags TEXT NOT NULL DEFAULT ''
             );
             CREATE TABLE IF NOT EXISTS messages (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 thread_id INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                 role TEXT NOT NULL,
                 content TEXT NOT NULL,
                 thinking TEXT NOT NULL DEFAULT '',
                 model TEXT,
                 thinking_elapsed_ms INTEGER NOT NULL DEFAULT 0,
                 eval_count INTEGER,
                 eval_duration_ns INTEGER,
                 prompt_eval_count INTEGER,
                 prompt_eval_duration_ns INTEGER,
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);",
        )
        .context("failed to initialize SQLite schema")?;

        // Inspect existing columns before migrating legacy Phase 2–4 databases so
        // unexpected SQLite errors are propagated instead of silently swallowed.
        let mut existing_cols = std::collections::HashSet::new();
        {
            let mut stmt = conn
                .prepare("PRAGMA table_info(threads)")
                .context("failed to inspect threads schema")?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
            for col in rows {
                existing_cols.insert(col?.to_ascii_lowercase());
            }
        }
        if !existing_cols.contains("pinned") {
            conn.execute(
                "ALTER TABLE threads ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0",
                [],
            )
            .context("failed to add pinned column to threads")?;
        }
        if !existing_cols.contains("tags") {
            conn.execute(
                "ALTER TABLE threads ADD COLUMN tags TEXT NOT NULL DEFAULT ''",
                [],
            )
            .context("failed to add tags column to threads")?;
        }
        Ok(())
    }

    pub fn create_thread(
        &self,
        title: &str,
        model: &str,
        system_prompt: Option<&str>,
    ) -> Result<i64> {
        let now = unix_now();
        self.conn.execute(
            "INSERT INTO threads (title, model, system_prompt, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![title, model, system_prompt, now, now],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn list_threads(&self) -> Result<Vec<ThreadSummary>> {
        let mut stmt = self.conn.prepare(
            "SELECT t.id, t.title, t.model, t.system_prompt,
                    (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id),
                    t.updated_at, t.pinned, t.tags
             FROM threads t
             ORDER BY t.pinned DESC, t.updated_at DESC, t.id DESC",
        )?;

        let rows = stmt.query_map([], |row| {
            Ok(ThreadSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                model: row.get(2)?,
                system_prompt: row.get(3)?,
                message_count: row.get::<_, i64>(4)?.max(0) as u32,
                updated_at: row.get(5)?,
                pinned: row.get::<_, i64>(6).unwrap_or(0) != 0,
                tags: row.get::<_, String>(7).unwrap_or_default(),
            })
        })?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    }

    pub fn load_thread(&self, thread_id: i64) -> Result<(ThreadSummary, Vec<StoredMessage>)> {
        let summary = self.conn.query_row(
            "SELECT t.id, t.title, t.model, t.system_prompt,
                    (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id),
                    t.updated_at, t.pinned, t.tags
             FROM threads t
             WHERE t.id = ?1",
            params![thread_id],
            |row| {
                Ok(ThreadSummary {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    model: row.get(2)?,
                    system_prompt: row.get(3)?,
                    message_count: row.get::<_, i64>(4)?.max(0) as u32,
                    updated_at: row.get(5)?,
                    pinned: row.get::<_, i64>(6).unwrap_or(0) != 0,
                    tags: row.get::<_, String>(7).unwrap_or_default(),
                })
            },
        )?;

        // A compaction summary has a newer id than the messages kept after it, but it
        // describes what came before them, so it is always loaded first.
        let mut stmt = self.conn.prepare(
            "SELECT id, role, content, thinking, model, thinking_elapsed_ms,
                    eval_count, eval_duration_ns, prompt_eval_count, prompt_eval_duration_ns
             FROM messages
             WHERE thread_id = ?1
             ORDER BY (role = 'system' AND substr(content, 1, length(?2)) = ?2) DESC, id ASC",
        )?;

        let rows = stmt.query_map(params![thread_id, COMPACT_SUMMARY_PREFIX], |row| {
            Ok(StoredMessage {
                id: row.get(0)?,
                role: row.get(1)?,
                content: row.get(2)?,
                thinking: row.get(3)?,
                model: row.get(4)?,
                thinking_elapsed_ms: row.get::<_, i64>(5)?.max(0) as u64,
                eval_count: row.get::<_, Option<i64>>(6)?.map(|v| v.max(0) as u64),
                eval_duration_ns: row.get::<_, Option<i64>>(7)?.map(|v| v.max(0) as u64),
                prompt_eval_count: row.get::<_, Option<i64>>(8)?.map(|v| v.max(0) as u64),
                prompt_eval_duration_ns: row.get::<_, Option<i64>>(9)?.map(|v| v.max(0) as u64),
            })
        })?;

        let mut msgs = Vec::new();
        for item in rows {
            msgs.push(item?);
        }

        Ok((summary, msgs))
    }

    pub fn append_message(&self, thread_id: i64, msg: &StoredMessage) -> Result<i64> {
        let now = unix_now();
        self.conn.execute(
            "INSERT INTO messages (
                thread_id, role, content, thinking, model, thinking_elapsed_ms,
                eval_count, eval_duration_ns, prompt_eval_count, prompt_eval_duration_ns, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                thread_id,
                msg.role,
                msg.content,
                msg.thinking,
                msg.model,
                msg.thinking_elapsed_ms as i64,
                msg.eval_count.map(|v| v as i64),
                msg.eval_duration_ns.map(|v| v as i64),
                msg.prompt_eval_count.map(|v| v as i64),
                msg.prompt_eval_duration_ns.map(|v| v as i64),
                now,
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        let _ = self.conn.execute(
            "UPDATE threads SET updated_at = ?1 WHERE id = ?2",
            params![now, thread_id],
        );
        Ok(id)
    }

    pub fn update_message(&self, msg: &StoredMessage) -> Result<()> {
        let now = unix_now();
        self.conn.execute(
            "UPDATE messages
             SET content = ?1,
                 thinking = ?2,
                 model = ?3,
                 thinking_elapsed_ms = ?4,
                 eval_count = ?5,
                 eval_duration_ns = ?6,
                 prompt_eval_count = ?7,
                 prompt_eval_duration_ns = ?8
             WHERE id = ?9",
            params![
                msg.content,
                msg.thinking,
                msg.model,
                msg.thinking_elapsed_ms as i64,
                msg.eval_count.map(|v| v as i64),
                msg.eval_duration_ns.map(|v| v as i64),
                msg.prompt_eval_count.map(|v| v as i64),
                msg.prompt_eval_duration_ns.map(|v| v as i64),
                msg.id,
            ],
        )?;
        let _ = self.conn.execute(
            "UPDATE threads
             SET updated_at = ?1
             WHERE id = (SELECT thread_id FROM messages WHERE id = ?2)",
            params![now, msg.id],
        );
        Ok(())
    }

    pub fn delete_message_by_id(&self, message_id: i64) -> Result<()> {
        self.conn.execute(
            "DELETE FROM messages WHERE id = ?1",
            params![message_id],
        )?;
        Ok(())
    }

    /// Atomically swap `old_ids` for a compaction summary, so a failure never loses history.
    pub fn replace_with_summary(
        &self,
        thread_id: i64,
        old_ids: &[i64],
        summary: &StoredMessage,
    ) -> Result<i64> {
        let tx = self.conn.unchecked_transaction()?;
        for id in old_ids {
            self.delete_message_by_id(*id)?;
        }
        let new_id = self.append_message(thread_id, summary)?;
        tx.commit()?;
        Ok(new_id)
    }

    pub fn rename_thread(&self, thread_id: i64, new_title: &str) -> Result<()> {
        let now = unix_now();
        self.conn.execute(
            "UPDATE threads SET title = ?1, updated_at = ?2 WHERE id = ?3",
            params![new_title.trim(), now, thread_id],
        )?;
        Ok(())
    }

    pub fn update_thread_meta(
        &self,
        thread_id: i64,
        model: &str,
        system_prompt: Option<&str>,
    ) -> Result<()> {
        let now = unix_now();
        self.conn.execute(
            "UPDATE threads SET model = ?1, system_prompt = ?2, updated_at = ?3 WHERE id = ?4",
            params![model, system_prompt, now, thread_id],
        )?;
        Ok(())
    }

    pub fn delete_thread(&self, thread_id: i64) -> Result<()> {
        self.conn.execute(
            "DELETE FROM threads WHERE id = ?1",
            params![thread_id],
        )?;
        Ok(())
    }

    pub fn set_thread_pinned(&self, thread_id: i64, pinned: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE threads SET pinned = ?1 WHERE id = ?2",
            params![if pinned { 1i64 } else { 0i64 }, thread_id],
        )?;
        Ok(())
    }

    pub fn set_thread_tags(&self, thread_id: i64, raw_tags: &str) -> Result<String> {
        let normalized = raw_tags
            .split(',')
            .map(|t| t.trim().trim_start_matches('#').to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(", ");
        self.conn.execute(
            "UPDATE threads SET tags = ?1 WHERE id = ?2",
            params![normalized, thread_id],
        )?;
        Ok(normalized)
    }

    pub fn fork_thread(
        &self,
        source_thread_id: i64,
        up_to_msg_id: Option<i64>,
        new_title: &str,
    ) -> Result<i64> {
        let (summary, msgs) = self.load_thread(source_thread_id)?;
        let tx = self.conn.unchecked_transaction()?;
        let now = unix_now();
        tx.execute(
            "INSERT INTO threads (title, model, system_prompt, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                new_title,
                summary.model,
                summary.system_prompt,
                now,
                now
            ],
        )?;
        let new_id = tx.last_insert_rowid();
        if !summary.tags.is_empty() {
            tx.execute(
                "UPDATE threads SET tags = ?1 WHERE id = ?2",
                params![summary.tags, new_id],
            )?;
        }
        for msg in msgs {
            tx.execute(
                "INSERT INTO messages (
                    thread_id, role, content, thinking, model, thinking_elapsed_ms,
                    eval_count, eval_duration_ns, prompt_eval_count, prompt_eval_duration_ns, created_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    new_id,
                    msg.role,
                    msg.content,
                    msg.thinking,
                    msg.model,
                    msg.thinking_elapsed_ms as i64,
                    msg.eval_count.map(|v| v as i64),
                    msg.eval_duration_ns.map(|v| v as i64),
                    msg.prompt_eval_count.map(|v| v as i64),
                    msg.prompt_eval_duration_ns.map(|v| v as i64),
                    now,
                ],
            )?;
            if let Some(limit_id) = up_to_msg_id {
                if msg.id == limit_id {
                    break;
                }
            }
        }
        tx.commit()?;
        Ok(new_id)
    }

    pub fn count_unpinned_older_than(&self, days: i64) -> Result<usize> {
        let cutoff = unix_now() - days.max(0) * 86_400;
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM threads WHERE pinned = 0 AND updated_at < ?1",
            params![cutoff],
            |row| row.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    pub fn delete_unpinned_older_than(&self, days: i64) -> Result<usize> {
        let cutoff = unix_now() - days.max(0) * 86_400;
        let deleted = self.conn.execute(
            "DELETE FROM threads WHERE pinned = 0 AND updated_at < ?1",
            params![cutoff],
        )?;
        Ok(deleted)
    }
}

pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn format_relative_time(ts: i64) -> String {
    let now = unix_now();
    let delta = (now - ts).max(0);
    if delta < 60 {
        "just now".to_string()
    } else if delta < 3600 {
        format!("{}m ago", delta / 60)
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3600)
    } else {
        format!("{}d ago", delta / 86_400)
    }
}

pub fn derive_title(first_user_prompt: &str) -> String {
    let clean = first_user_prompt
        .lines()
        .next()
        .unwrap_or("New thread")
        .trim();
    if clean.is_empty() {
        return "New thread".to_string();
    }
    let mut out = String::new();
    for ch in clean.chars().take(48) {
        out.push(ch);
    }
    if clean.chars().count() > 48 {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_msg(role: &str, content: &str) -> StoredMessage {
        StoredMessage {
            id: 0,
            role: role.to_string(),
            content: content.to_string(),
            thinking: String::new(),
            model: Some("qwen3:8b".to_string()),
            thinking_elapsed_ms: 0,
            eval_count: None,
            eval_duration_ns: None,
            prompt_eval_count: None,
            prompt_eval_duration_ns: None,
        }
    }

    #[test]
    fn forks_thread_and_preserves_messages() {
        let store = HistoryStore::open_in_memory().unwrap();
        let tid = store.create_thread("Main", "qwen3:8b", Some("sys")).unwrap();
        let m1 = store.append_message(tid, &sample_msg("user", "hi")).unwrap();
        let _m2 = store.append_message(tid, &sample_msg("assistant", "hello")).unwrap();
        let _m3 = store.append_message(tid, &sample_msg("user", "later")).unwrap();

        let full_fork = store.fork_thread(tid, None, "Main (fork)").unwrap();
        let (_, full_msgs) = store.load_thread(full_fork).unwrap();
        assert_eq!(full_msgs.len(), 3);

        let partial_fork = store.fork_thread(tid, Some(m1), "Main (branch)").unwrap();
        let (_, partial_msgs) = store.load_thread(partial_fork).unwrap();
        assert_eq!(partial_msgs.len(), 1);
        assert_eq!(partial_msgs[0].content, "hi");
    }

    #[test]
    fn failed_fork_rolls_back_partial_thread() {
        let store = HistoryStore::open_in_memory().unwrap();
        let tid = store.create_thread("Main", "qwen3:8b", None).unwrap();
        store.append_message(tid, &sample_msg("user", "first")).unwrap();
        store.append_message(tid, &sample_msg("assistant", "fail")).unwrap();
        store
            .conn
            .execute_batch(
                "CREATE TRIGGER fail_fork_message BEFORE INSERT ON messages
                 WHEN NEW.content = 'fail'
                 BEGIN SELECT RAISE(ABORT, 'injected test failure'); END;",
            )
            .unwrap();

        assert!(store.fork_thread(tid, None, "Partial fork").is_err());
        assert_eq!(store.list_threads().unwrap().len(), 1);
    }

    #[test]
    fn supports_pinning_tags_and_bulk_cleanup_of_unpinned() {
        let store = HistoryStore::open_in_memory().unwrap();
        let t_pin = store.create_thread("Pinned", "qwen3:8b", None).unwrap();
        let t_old = store.create_thread("Old", "qwen3:8b", None).unwrap();
        store.set_thread_pinned(t_pin, true).unwrap();
        let tags = store.set_thread_tags(t_pin, "#Rust, TUI , ").unwrap();
        assert_eq!(tags, "rust, tui");

        let ancient = unix_now() - 40 * 86_400;
        store
            .conn
            .execute(
                "UPDATE threads SET updated_at = ?1 WHERE id IN (?2, ?3)",
                params![ancient, t_pin, t_old],
            )
            .unwrap();

        let list = store.list_threads().unwrap();
        assert!(list[0].pinned);
        assert_eq!(list[0].id, t_pin);
        assert_eq!(store.count_unpinned_older_than(30).unwrap(), 1);
        assert_eq!(store.delete_unpinned_older_than(30).unwrap(), 1);
        let remaining = store.list_threads().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, t_pin);
    }

    #[test]
    fn init_schema_is_idempotent_and_migrates_legacy_threads_table() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE threads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                model TEXT NOT NULL,
                system_prompt TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );",
        )
        .unwrap();

        HistoryStore::init_schema(&conn).unwrap();
        HistoryStore::init_schema(&conn).unwrap();

        let store = HistoryStore { conn };
        let tid = store.create_thread("Legacy", "qwen3:8b", None).unwrap();
        store.set_thread_pinned(tid, true).unwrap();
        assert_eq!(store.set_thread_tags(tid, "ok").unwrap(), "ok");
        let list = store.list_threads().unwrap();
        assert_eq!(list.len(), 1);
        assert!(list[0].pinned);
        assert_eq!(list[0].tags, "ok");
    }
}
