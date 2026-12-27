use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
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

    // Compact rolling window when file grows large
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() > 8 * 1024 * 1024 {
            let _ = compact_memory_log(path, MAX_MEMORY_ENTRIES);
        }
    }
    Ok(())
}

fn compact_memory_log(path: &Path, keep_last: usize) -> Result<(), String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read memory log failed: {e}"))?;
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() <= keep_last {
        return Ok(());
    }
    let trimmed = lines[lines.len() - keep_last..].join("\n") + "\n";
    fs::write(path, trimmed).map_err(|e| format!("compact memory log failed: {e}"))
}

/// Hybrid local desktop memory search: keyword matching + optional DINOv2 visual vector similarity + recency boost.
pub fn search_memory(
    path: &Path,
    query: &str,
    query_vec: Option<&[f32]>,
    since_minutes: Option<u64>,
    limit: usize,
) -> Vec<MemoryHit> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let cutoff_ms = since_minutes
        .map(|mins| now_ms().saturating_sub(mins.saturating_mul(60_000)))
        .unwrap_or(0);
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut scored: Vec<MemoryHit> = Vec::new();
    for line in raw.lines() {
        let Ok(ent) = serde_json::from_str::<MemoryEntry>(line) else {
            continue;
        };
        if ent.ts_ms < cutoff_ms {
            continue;
        }
        let hay = format!(
            "{} {} {}",
            ent.window_title, ent.ocr_text, ent.note
        )
        .to_ascii_lowercase();

        let mut text_score = 0.0f32;
        if !tokens.is_empty() {
            let mut matched = 0usize;
            for tok in &tokens {
                if hay.contains(tok) {
                    matched += 1;
                }
            }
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
                window_title: ent.window_title,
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
}
