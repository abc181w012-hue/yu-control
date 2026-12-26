use std::env;
use std::fs;
use std::path::{Path, PathBuf};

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

pub fn match_local_macro(
    path: &Path,
    goal: &str,
    min_success_count: u32,
) -> Option<LocalMacroEntry> {
    let key = normalize_goal_key(goal);
    if key.is_empty() || !path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    let entries: Vec<LocalMacroEntry> = serde_json::from_str(&raw).ok()?;
    entries.into_iter().find(|e| {
        e.goal_key == key
            && !e.actions.is_empty()
            && e.success_count >= min_success_count.max(1)
            && e.fail_count <= e.success_count
    })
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
            let _ = fs::write(path, serialized);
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
