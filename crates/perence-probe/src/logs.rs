use crate::protocol::LogEntry;
use chrono::Utc;
use std::collections::BTreeMap;
use std::fs::{File, Metadata};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::PathBuf;

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

pub fn parse_log_line(
    id: u64,
    node_id: &str,
    source: &str,
    ts_ms: i64,
    line: &str,
) -> LogEntry {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let mut tokens = trimmed.split_whitespace().peekable();

    let mut level = "INFO".to_string();
    let mut component = source.to_string();
    let mut msg_parts = Vec::new();
    let mut fields = BTreeMap::new();

    if let Some(&first) = tokens.peek()
        && first.len() >= 19
        && first.chars().nth(4) == Some('-')
        && first.chars().nth(7) == Some('-')
    {
        tokens.next();
    }

    if let Some(&tok) = tokens.peek() {
        let upper = tok.trim_matches(['[', ']', ':']).to_ascii_uppercase();
        if matches!(
            upper.as_str(),
            "ERROR" | "WARN" | "WARNING" | "INFO" | "DEBUG" | "TRACE"
        ) {
            level = if upper == "WARNING" {
                "WARN".to_string()
            } else {
                upper
            };
            tokens.next();
        }
    }

    if let Some(&tok) = tokens.peek()
        && !tok.contains('=')
        && (tok.contains("::") || tok.ends_with(':') || (tok.starts_with('[') && tok.ends_with(']')))
    {
        component = tok.trim_matches(['[', ']', ':']).to_string();
        tokens.next();
    }

    for tok in tokens {
        if let Some((k, raw_v)) = tok.split_once('=')
            && !k.is_empty()
            && k.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '-')
        {
            let v_clean = raw_v.trim_matches([',', ';', '"', '\'']);
            let val = if v_clean == "true" {
                serde_json::Value::Bool(true)
            } else if v_clean == "false" {
                serde_json::Value::Bool(false)
            } else if let Ok(i) = v_clean.parse::<i64>() {
                serde_json::Value::Number(i.into())
            } else if let Ok(f) = v_clean.parse::<f64>()
                && let Some(n) = serde_json::Number::from_f64(f)
            {
                serde_json::Value::Number(n)
            } else {
                serde_json::Value::String(v_clean.to_string())
            };
            fields.insert(k.to_string(), val);
        } else {
            msg_parts.push(tok);
        }
    }

    let message = if msg_parts.is_empty() {
        trimmed.to_string()
    } else {
        msg_parts.join(" ")
    };

    LogEntry {
        id,
        node_id: node_id.to_string(),
        ts_ms,
        level,
        source: source.to_string(),
        component,
        message,
        fields,
        raw: trimmed.to_string(),
    }
}

struct WatchedFile {
    path: PathBuf,
    source: String,
    inode: Option<u64>,
    offset: u64,
}

pub struct LogTailer {
    files: Vec<WatchedFile>,
}

impl LogTailer {
    pub fn new(paths: Vec<PathBuf>) -> Self {
        let files = paths
            .into_iter()
            .map(|path| {
                let source = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("engine")
                    .to_string();
                WatchedFile {
                    path,
                    source,
                    inode: None,
                    offset: 0,
                }
            })
            .collect();
        Self { files }
    }

    /// Initialize existing files to EOF so live tailing only streams new lines.
    pub fn seek_to_end(&mut self) {
        for wf in &mut self.files {
            if let Ok(meta) = std::fs::metadata(&wf.path) {
                wf.inode = file_inode(&meta);
                wf.offset = meta.len();
            }
        }
    }

    pub fn poll(&mut self, node_id: &str, next_id: &mut u64) -> Vec<LogEntry> {
        let mut entries = Vec::new();
        let now_ms = Utc::now().timestamp_millis();

        for wf in &mut self.files {
            let Ok(meta) = std::fs::metadata(&wf.path) else {
                continue;
            };
            let curr_ino = file_inode(&meta);
            let curr_len = meta.len();

            if wf.inode != curr_ino || curr_len < wf.offset {
                wf.inode = curr_ino;
                wf.offset = 0;
            }
            if curr_len == wf.offset {
                continue;
            }

            let Ok(mut file) = File::open(&wf.path) else {
                continue;
            };
            if file.seek(SeekFrom::Start(wf.offset)).is_err() {
                continue;
            }
            let mut reader = BufReader::new(file);
            let mut line = String::new();
            while let Ok(bytes) = reader.read_line(&mut line) {
                if bytes == 0 {
                    break;
                }
                wf.offset += bytes as u64;
                if !line.trim().is_empty() {
                    let id = *next_id;
                    *next_id += 1;
                    entries.push(parse_log_line(id, node_id, &wf.source, now_ms, &line));
                }
                line.clear();
            }
        }
        entries
    }
}

fn file_inode(meta: &Metadata) -> Option<u64> {
    #[cfg(unix)]
    {
        Some(meta.ino())
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        None
    }
}
