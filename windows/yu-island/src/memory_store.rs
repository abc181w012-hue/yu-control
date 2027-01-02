use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

const MAX_MEMORY_ENTRIES: usize = 2000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub ts_ms: u64,
    pub window_title: String,
    pub ocr_text: String,
    #[serde(default)]
    pub note: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cls_vec: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryHit {
    pub ts_ms: u64,
    pub window_title: String,
    pub snippet: String,
    pub score: f32,
}

pub fn default_memory_path() -> PathBuf {
    let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    PathBuf::from(home)
        .join(".yu-control")
        .join("memory")
        .join("timeline.jsonl")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot.clamp(-1.0, 1.0)
}

struct IndexedMemoryItem {
    entry: MemoryEntry,
    hay_lower: String,
}

struct CachedMemoryTimeline {
    file_len: u64,
    items: VecDeque<IndexedMemoryItem>,
}

static MEMORY_TIMELINE_CACHE: OnceLock<RwLock<HashMap<PathBuf, CachedMemoryTimeline>>> =
    OnceLock::new();

fn memory_cache() -> &'static RwLock<HashMap<PathBuf, CachedMemoryTimeline>> {
    MEMORY_TIMELINE_CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn build_indexed_item(entry: MemoryEntry) -> IndexedMemoryItem {
    let hay_lower = format!("{} {} {}", entry.window_title, entry.ocr_text, entry.note)
        .to_ascii_lowercase();
    IndexedMemoryItem { entry, hay_lower }
}

/// Append a semantic desktop observation snapshot to the local JSONL timeline (with rolling retention).
pub fn append_memory_entry(
    path: &Path,
    window_title: &str,
    ocr_text: &str,
    note: &str,
    cls_vec: Vec<f32>,
) -> Result<(), String> {
    if window_title.trim().is_empty() && ocr_text.trim().is_empty() && note.trim().is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create memory dir failed: {e}"))?;
    }
    let entry = MemoryEntry {
        ts_ms: now_ms(),
        window_title: window_title.trim().to_string(),
        ocr_text: ocr_text.chars().take(1200).collect(),
        note: note.trim().to_string(),
        cls_vec,
    };
    let line = serde_json::to_string(&entry).map_err(|e| format!("serialize memory failed: {e}"))?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open memory log failed: {e}"))?;
    writeln!(file, "{line}").map_err(|e| format!("write memory failed: {e}"))?;

    let mut compacted = false;
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() > 8 * 1024 * 1024 {
            compacted = compact_memory_log(path, MAX_MEMORY_ENTRIES).is_ok();
        }
    }
    let new_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if let Ok(mut map) = memory_cache().write() {
        if compacted {
            map.remove(path);
        } else if let Some(tl) = map.get_mut(path) {
            if tl.items.len() >= MAX_MEMORY_ENTRIES * 2 {
                tl.items.pop_front();
            }
            tl.items.push_back(build_indexed_item(entry));
            tl.file_len = new_len;
        }
    }
    Ok(())
}

fn tokenize_hybrid_query(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if !buf.is_empty() {
            out.push(std::mem::take(buf));
        }
    };
    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.len() == 1 {
            out.push(run[0].to_string());
        } else if run.len() >= 2 {
            for pair in run.windows(2) {
                let mut s = String::with_capacity(6);
                s.push(pair[0]);
                s.push(pair[1]);
                out.push(s);
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '#') {
            flush_cjk(&mut cjk_run, &mut tokens);
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
            flush_ascii(&mut ascii_buf, &mut tokens);
            cjk_run.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_ascii(&mut ascii_buf, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

fn compact_memory_log(path: &Path, keep_last: usize) -> Result<(), String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read memory log failed: {e}"))?;
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() <= keep_last {
        return Ok(());
    }
    let trimmed = lines[lines.len() - keep_last..].join("\n") + "\n";
    let tmp_path = path.with_extension("jsonl.tmp");
    fs::write(&tmp_path, &trimmed).map_err(|e| format!("write temp memory log failed: {e}"))?;
    if fs::rename(&tmp_path, path).is_err() {
        fs::write(path, trimmed).map_err(|e| format!("compact memory log failed: {e}"))?;
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

fn score_indexed_items(
    items: &VecDeque<IndexedMemoryItem>,
    tokens: &[String],
    query_vec: Option<&[f32]>,
    cutoff_ms: u64,
    limit: usize,
) -> Vec<MemoryHit> {
    let mut scored: Vec<MemoryHit> = Vec::new();
    for item in items {
        let ent = &item.entry;
        if ent.ts_ms < cutoff_ms {
            continue;
        }
        let mut text_score = 0.0f32;
        if !tokens.is_empty() {
            let matched = tokens
                .iter()
                .filter(|tok| item.hay_lower.contains(tok.as_str()))
                .count();
            text_score = (matched as f32) / (tokens.len() as f32);
        }
        let vec_score = query_vec
            .map(|qv| cosine_sim(qv, &ent.cls_vec).max(0.0))
            .unwrap_or(0.0);

        let total = if query_vec.is_some() && !tokens.is_empty() {
            0.65 * text_score + 0.35 * vec_score
        } else if !tokens.is_empty() {
            text_score
        } else {
            vec_score.max(0.1)
        };

        if total > 0.0 {
            let snippet_src = if !ent.note.is_empty() {
                format!("{} | {}", ent.note, ent.ocr_text)
            } else {
                ent.ocr_text.clone()
            };
            let snippet: String = snippet_src.chars().take(180).collect();
            scored.push(MemoryHit {
                ts_ms: ent.ts_ms,
                window_title: ent.window_title.clone(),
                snippet,
                score: total,
            });
        }
    }

    scored.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.ts_ms.cmp(&a.ts_ms))
    });
    scored.truncate(limit.clamp(1, 20));
    scored
}

/// Hybrid local desktop memory search backed by an in-memory pre-tokenized timeline cache.
pub fn search_memory(
    path: &Path,
    query: &str,
    query_vec: Option<&[f32]>,
    since_minutes: Option<u64>,
    limit: usize,
) -> Vec<MemoryHit> {
    let Ok(meta) = fs::metadata(path) else {
        return Vec::new();
    };
    let disk_len = meta.len();
    let cutoff_ms = since_minutes
        .map(|mins| now_ms().saturating_sub(mins.saturating_mul(60_000)))
        .unwrap_or(0);
    let tokens = tokenize_hybrid_query(query);

    if let Ok(map) = memory_cache().read() {
        if let Some(tl) = map.get(path) {
            if tl.file_len == disk_len {
                return score_indexed_items(&tl.items, &tokens, query_vec, cutoff_ms, limit);
            }
        }
    }

    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut items = VecDeque::new();
    for line in raw.lines() {
        if let Ok(ent) = serde_json::from_str::<MemoryEntry>(line) {
            items.push_back(build_indexed_item(ent));
        }
    }
    let out = score_indexed_items(&items, &tokens, query_vec, cutoff_ms, limit);
    if let Ok(mut map) = memory_cache().write() {
        map.insert(
            path.to_path_buf(),
            CachedMemoryTimeline {
                file_len: disk_len,
                items,
            },
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_store_appends_and_retrieves_hybrid_text_and_vector_hits() {
        let tmp = std::env::temp_dir().join("yu_memory_test_timeline.jsonl");
        let _ = fs::remove_file(&tmp);
        append_memory_entry(
            &tmp,
            "AutoCAD 2024 - baseplate.dwg",
            "FLANGE 150x100 HOLE R20",
            "Generated baseplate DXF",
            vec![1.0, 0.0, 0.0],
        )
        .unwrap();
        append_memory_entry(
            &tmp,
            "WeChat",
            "Order #88291 shipped today",
            "",
            vec![0.0, 1.0, 0.0],
        )
        .unwrap();

        let hits = search_memory(&tmp, "order 88291", None, Some(60), 5);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].window_title.contains("WeChat"));

        let v_hits = search_memory(&tmp, "", Some(&[0.99, 0.01, 0.0]), Some(60), 1);
        assert_eq!(v_hits.len(), 1);
        assert!(v_hits[0].window_title.contains("AutoCAD"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn memory_store_matches_cjk_unspaced_sentences() {
        let tmp = std::env::temp_dir().join("yu_memory_test_cjk.jsonl");
        let _ = fs::remove_file(&tmp);
        append_memory_entry(
            &tmp,
            "微信",
            "顺丰快递单号 SF1029384 今日已签收",
            "物流通知",
            Vec::new(),
        )
        .expect("append cjk entry");

        let hits = search_memory(&tmp, "帮我查一下顺丰快递单号", None, Some(60), 3);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.contains("SF1029384"));
        let _ = fs::remove_file(&tmp);
    }
}
