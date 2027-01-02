use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalMacroEntry {
    pub goal_key: String,
    pub raw_goal: String,
    pub actions: Vec<String>,
    #[serde(default = "default_one")]
    pub success_count: u32,
    #[serde(default)]
    pub fail_count: u32,
    #[serde(default)]
    pub updated_at: f64,
}

fn default_one() -> u32 {
    1
}

pub fn default_macros_path() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".yu-control").join("macros.json")
}

pub fn normalize_goal_key(goal: &str) -> String {
    goal.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

struct CachedMacroTable {
    file_len: u64,
    by_key: HashMap<String, LocalMacroEntry>,
}

static MACRO_TABLE_CACHE: OnceLock<RwLock<HashMap<PathBuf, CachedMacroTable>>> = OnceLock::new();

fn macro_cache() -> &'static RwLock<HashMap<PathBuf, CachedMacroTable>> {
    MACRO_TABLE_CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn match_local_macro(
    path: &Path,
    goal: &str,
    min_success_count: u32,
) -> Option<LocalMacroEntry> {
    let key = normalize_goal_key(goal);
    if key.is_empty() {
        return None;
    }
    let meta = fs::metadata(path).ok()?;
    let disk_len = meta.len();
    let min_req = min_success_count.max(1);

    if let Ok(map) = macro_cache().read() {
        if let Some(tbl) = map.get(path) {
            if tbl.file_len == disk_len {
                return tbl
                    .by_key
                    .get(&key)
                    .filter(|e| {
                        !e.actions.is_empty()
                            && e.success_count >= min_req
                            && e.fail_count <= e.success_count
                    })
                    .cloned();
            }
        }
    }

    let raw = fs::read_to_string(path).ok()?;
    let entries: Vec<LocalMacroEntry> = serde_json::from_str(&raw).ok()?;
    let mut by_key = HashMap::with_capacity(entries.len());
    for ent in entries {
        by_key.insert(ent.goal_key.clone(), ent);
    }
    let hit = by_key
        .get(&key)
        .filter(|e| {
            !e.actions.is_empty()
                && e.success_count >= min_req
                && e.fail_count <= e.success_count
        })
        .cloned();
    if let Ok(mut map) = macro_cache().write() {
        map.insert(
            path.to_path_buf(),
            CachedMacroTable {
                file_len: disk_len,
                by_key,
            },
        );
    }
    hit
}

pub fn record_macro_success(path: &Path, goal: &str, wire_actions: &[String]) {
    let key = normalize_goal_key(goal);
    if key.is_empty() || wire_actions.is_empty() || wire_actions.len() > 12 {
        return;
    }
    let mut entries: Vec<LocalMacroEntry> = fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    if let Some(existing) = entries.iter_mut().find(|e| e.goal_key == key && e.actions == wire_actions) {
        existing.success_count = existing.success_count.saturating_add(1);
        existing.updated_at = now;
    } else {
        entries.retain(|e| e.goal_key != key);
        entries.push(LocalMacroEntry {
            goal_key: key,
            raw_goal: goal.trim().to_string(),
            actions: wire_actions.to_vec(),
            success_count: 1,
            fail_count: 0,
            updated_at: now,
        });
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(serialized) = serde_json::to_string_pretty(&entries) {
        if fs::write(path, &serialized).is_ok() {
            let disk_len = serialized.len() as u64;
            let mut by_key = HashMap::with_capacity(entries.len());
            for ent in entries {
                by_key.insert(ent.goal_key.clone(), ent);
            }
            if let Ok(mut map) = macro_cache().write() {
                map.insert(
                    path.to_path_buf(),
                    CachedMacroTable {
                        file_len: disk_len,
                        by_key,
                    },
                );
            }
        }
    }
}

pub fn record_macro_failure(path: &Path, goal_key: &str) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let Ok(mut entries) = serde_json::from_str::<Vec<LocalMacroEntry>>(&raw) else {
        return;
    };
    let mut changed = false;
    for e in &mut entries {
        if e.goal_key == goal_key {
            e.fail_count = e.fail_count.saturating_add(1);
            changed = true;
        }
    }
    if changed {
        if let Ok(serialized) = serde_json::to_string_pretty(&entries) {
            if fs::write(path, &serialized).is_ok() {
                if let Ok(mut map) = macro_cache().write() {
                    map.remove(path);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{match_local_macro, normalize_goal_key, record_macro_failure, LocalMacroEntry};
    use std::fs;

    #[test]
    fn local_macro_matches_and_demotes_after_failures() {
        assert_eq!(normalize_goal_key("  Open   Daily  "), "open daily");
        let tmp = std::env::temp_dir().join("yu_island_macro_test.json");
        let entries = vec![LocalMacroEntry {
            goal_key: "打开日报".into(),
            raw_goal: "打开日报".into(),
            actions: vec!["click 300 200".into()],
            success_count: 2,
            fail_count: 0,
            updated_at: 1.0,
        }];
        fs::write(&tmp, serde_json::to_string(&entries).unwrap()).unwrap();

        let hit = match_local_macro(&tmp, "  打开日报 ", 2);
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().actions, vec!["click 300 200"]);

        record_macro_failure(&tmp, "打开日报");
        record_macro_failure(&tmp, "打开日报");
        record_macro_failure(&tmp, "打开日报");
        assert!(match_local_macro(&tmp, "打开日报", 2).is_none());

        let _ = fs::remove_file(&tmp);
    }
}
