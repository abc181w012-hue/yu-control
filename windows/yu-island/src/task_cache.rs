//! Dual-layer self-healing task cache (inspired by `web-infra-dev/midscene` `TaskCache`):
//! caches semantic UIA locate targets (`LocateCacheRecord`) and multi-step wire action plans
//! (`PlanCacheRecord`), blocks stale entries immediately when post-action verification fails,
//! and heals dirty entries in-place when fresh execution succeeds.

#![allow(dead_code)]

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use serde::{Deserialize, Serialize};

use crate::win_uia::UiaAnchor;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocateCacheRecord {
    pub app_key: String,
    pub goal_key: String,
    pub role: String,
    pub label: String,
    pub rel_x_milli: i32,
    pub rel_y_milli: i32,
    pub hits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanCacheRecord {
    pub app_key: String,
    pub goal_key: String,
    pub wire_steps: Vec<String>,
    pub hits: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SelfHealingTaskCache {
    #[serde(default)]
    pub locate_entries: HashMap<String, LocateCacheRecord>,
    #[serde(default)]
    pub plan_entries: HashMap<String, PlanCacheRecord>,
    #[serde(default)]
    pub stale_locate_keys: HashSet<String>,
    #[serde(default)]
    pub stale_plan_keys: HashSet<String>,
}

fn is_numeric_badge_inner(s: &str) -> bool {
    let trimmed = s.trim();
    !trimmed.is_empty()
        && trimmed.chars().any(|c| c.is_ascii_digit())
        && trimmed.chars().all(|c| {
            c.is_ascii_digit() || matches!(c, '+' | '%' | ':' | '/' | '-' | '.' | ' ')
        })
}

fn matching_close_bracket(open: char) -> Option<char> {
    match open {
        '(' => Some(')'),
        '[' => Some(']'),
        '（' => Some('）'),
        '【' => Some('】'),
        _ => None,
    }
}

fn strip_bracketed_numeric_badges(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        if let Some(close_ch) = matching_close_bracket(chars[i]) {
            let mut end = None;
            for (offset, &ch) in chars[i + 1..].iter().enumerate() {
                if offset > 24 || matching_close_bracket(ch).is_some() {
                    break;
                }
                if ch == close_ch {
                    end = Some(i + 1 + offset);
                    break;
                }
            }
            if let Some(close_idx) = end {
                let inner: String = chars[i + 1..close_idx].iter().collect();
                if is_numeric_badge_inner(&inner) {
                    out.push(' ');
                    i = close_idx + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn is_pure_dynamic_number_or_timestamp(tok: &str) -> bool {
    tok.chars().any(|c| c.is_ascii_digit())
        && tok
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, ':' | '/' | '-' | '.' | '+' | '%'))
}

fn strip_inline_digits_and_time(tok: &str) -> String {
    let chars: Vec<char> = tok.chars().collect();
    let mut out = String::with_capacity(tok.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_digit() {
            i += 1;
            while i < chars.len()
                && (chars[i].is_ascii_digit()
                    || (matches!(chars[i], ':' | '.' | '+' | '%')
                        && (chars[i] == '+'
                            || chars[i] == '%'
                            || chars.get(i + 1).is_some_and(|n| n.is_ascii_digit()))))
            {
                i += 1;
            }
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Normalize a window/process title by stripping unread counts (`(3)`, `（99+）`, `[12]`),
/// dynamic timestamps/dates (`18:40`, `2026-12-30`), dynamic numbers, and folding case/whitespace.
pub fn normalize_app_key(app_title: &str) -> String {
    let unbadged = strip_bracketed_numeric_badges(app_title).replace('\u{3000}', " ");
    let lowered = unbadged.to_lowercase();
    let mut cleaned_tokens: Vec<String> = Vec::new();

    for raw_tok in lowered.split_whitespace() {
        if matches!(raw_tok, "am" | "pm")
            && cleaned_tokens.last().is_none()
        {
            continue;
        }
        if is_pure_dynamic_number_or_timestamp(raw_tok) {
            continue;
        }
        let stripped = strip_inline_digits_and_time(raw_tok);
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "-" | "—" | "|" | "·")
            && cleaned_tokens
                .last()
                .is_none_or(|prev| matches!(prev.as_str(), "-" | "—" | "|" | "·"))
        {
            continue;
        }
        cleaned_tokens.push(trimmed.to_string());
    }

    while cleaned_tokens
        .last()
        .is_some_and(|last| matches!(last.as_str(), "-" | "—" | "|" | "·"))
    {
        cleaned_tokens.pop();
    }

    if cleaned_tokens.is_empty() {
        "global".to_string()
    } else {
        cleaned_tokens.join(" ")
    }
}

/// Normalize a user goal instruction by folding case and collapsing all whitespace runs.
pub fn normalize_goal_key(goal: &str) -> String {
    goal.replace('\u{3000}', " ")
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Compute a canonical `"<app_key>::<goal_key>"` lookup key insensitive to unread counts,
/// dynamic window timestamps, casing, and extra whitespace.
pub fn normalize_cache_key(app_title: &str, goal: &str) -> String {
    format!(
        "{}::{}",
        normalize_app_key(app_title),
        normalize_goal_key(goal)
    )
}

impl SelfHealingTaskCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn normalize_cache_key(app_title: &str, goal: &str) -> String {
        normalize_cache_key(app_title, goal)
    }

    /// Look up a cached semantic locate record. Returns `None` immediately if the key has been
    /// marked stale after a failed post-action screen transition check.
    pub fn lookup_locate(&mut self, app_title: &str, goal: &str) -> Option<LocateCacheRecord> {
        let key = normalize_cache_key(app_title, goal);
        if self.stale_locate_keys.contains(&key) {
            return None;
        }
        let rec = self.locate_entries.get_mut(&key)?;
        rec.hits = rec.hits.saturating_add(1);
        Some(rec.clone())
    }

    /// Mark a cached locate entry as stale when acting on it fails to produce expected UI change.
    pub fn mark_locate_stale(&mut self, app_title: &str, goal: &str) {
        let key = normalize_cache_key(app_title, goal);
        self.stale_locate_keys.insert(key);
    }

    /// Record a fresh locate target or heal a previously stale locate entry in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn record_or_heal_locate(
        &mut self,
        app_title: &str,
        goal: &str,
        role: &str,
        label: &str,
        rel_x_milli: i32,
        rel_y_milli: i32,
    ) {
        let app_key = normalize_app_key(app_title);
        let goal_key = normalize_goal_key(goal);
        if goal_key.is_empty() {
            return;
        }
        let key = format!("{app_key}::{goal_key}");
        self.stale_locate_keys.remove(&key);
        self.locate_entries.insert(
            key,
            LocateCacheRecord {
                app_key,
                goal_key,
                role: role.trim().to_string(),
                label: label.trim().to_string(),
                rel_x_milli,
                rel_y_milli,
                hits: 0,
            },
        );
    }

    /// Look up a cached multi-step wire plan. Returns `None` if the key is marked stale.
    pub fn lookup_plan(&mut self, app_title: &str, goal: &str) -> Option<PlanCacheRecord> {
        let key = normalize_cache_key(app_title, goal);
        if self.stale_plan_keys.contains(&key) {
            return None;
        }
        let rec = self.plan_entries.get_mut(&key)?;
        if rec.wire_steps.is_empty() {
            return None;
        }
        rec.hits = rec.hits.saturating_add(1);
        Some(rec.clone())
    }

    /// Mark a cached wire plan as stale so future turns re-plan and heal in-place.
    pub fn mark_plan_stale(&mut self, app_title: &str, goal: &str) {
        let key = normalize_cache_key(app_title, goal);
        self.stale_plan_keys.insert(key);
    }

    /// Record a fresh multi-step wire plan or heal a stale plan entry in-place.
    pub fn record_or_heal_plan(
        &mut self,
        app_title: &str,
        goal: &str,
        wire_steps: Vec<String>,
    ) {
        let app_key = normalize_app_key(app_title);
        let goal_key = normalize_goal_key(goal);
        if goal_key.is_empty() || wire_steps.is_empty() {
            return;
        }
        let key = format!("{app_key}::{goal_key}");
        self.stale_plan_keys.remove(&key);
        self.plan_entries.insert(
            key,
            PlanCacheRecord {
                app_key,
                goal_key,
                wire_steps,
                hits: 0,
            },
        );
    }

    /// Load persisted task cache from JSON on disk, returning an empty cache if missing or invalid.
    pub fn load_from_disk(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str::<Self>(&raw).unwrap_or_default()
    }

    /// Persist task cache atomically to disk under `path`.
    pub fn save_to_disk(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create task cache dir failed: {e}"))?;
            }
        }
        let serialized = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize task cache failed: {e}"))?;
        let tmp_path = path.with_extension("json.tmp");
        if fs::write(&tmp_path, &serialized).is_ok() {
            if fs::rename(&tmp_path, path).is_ok() {
                return Ok(());
            }
            let _ = fs::remove_file(&tmp_path);
        }
        fs::write(path, serialized).map_err(|e| format!("write task cache failed: {e}"))
    }
}

/// Default persistent storage location: `%LOCALAPPDATA%\MiniSkydive\task_cache.json`.
pub fn default_task_cache_path() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("MiniSkydive")
                .join("task_cache.json");
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let trimmed = profile.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("AppData")
                .join("Local")
                .join("MiniSkydive")
                .join("task_cache.json");
        }
    }
    PathBuf::from(".")
        .join("MiniSkydive")
        .join("task_cache.json")
}

/// Process-wide singleton `SelfHealingTaskCache`, lazily hydrated from `default_task_cache_path()`.
pub fn global_task_cache() -> &'static Mutex<SelfHealingTaskCache> {
    static GLOBAL_CACHE: OnceLock<Mutex<SelfHealingTaskCache>> = OnceLock::new();
    GLOBAL_CACHE.get_or_init(|| {
        let path = default_task_cache_path();
        Mutex::new(SelfHealingTaskCache::load_from_disk(&path))
    })
}

/// Match a `LocateCacheRecord` against live `UiaAnchor` controls by exact role and trimmed name.
pub fn resolve_cached_anchor<'a>(
    rec: &LocateCacheRecord,
    anchors: &'a [UiaAnchor],
) -> Option<&'a UiaAnchor> {
    let target_role = rec.role.trim();
    let target_label = rec.label.trim();
    anchors
        .iter()
        .find(|a| a.role.eq_ignore_ascii_case(target_role) && a.name.trim() == target_label)
}

#[cfg(test)]
mod tests {
    use super::{
        default_task_cache_path, normalize_cache_key, resolve_cached_anchor, SelfHealingTaskCache,
    };
    use crate::win_uia::UiaAnchor;
    use std::fs;

    #[test]
    fn lookup_hits_across_dynamic_window_titles_and_resolves_uia_anchor() {
        let k1 = normalize_cache_key("(3) 微信 - 文件传输助手 18:40", "  点击   发送 ");
        let k2 = normalize_cache_key("微信（99+） - 文件传输助手 21:05:33", "点击 发送");
        assert_eq!(k1, k2);

        let mut cache = SelfHealingTaskCache::new();
        cache.record_or_heal_locate(
            "(3) 微信 - 文件传输助手 18:40",
            "点击 发送",
            "Button",
            "发送",
            880,
            920,
        );
        cache.record_or_heal_plan(
            "Inbox [12] - Mail 2026-12-30",
            "  Archive   Current  ",
            vec!["click @u4".into(), "press enter".into()],
        );

        let hit1 = cache
            .lookup_locate("微信（99+） - 文件传输助手 21:05:33", "  点击 发送  ")
            .expect("expected locate cache hit");
        assert_eq!(hit1.role, "Button");
        assert_eq!(hit1.label, "发送");
        assert_eq!(hit1.rel_x_milli, 880);
        assert_eq!(hit1.rel_y_milli, 920);
        assert_eq!(hit1.hits, 1);

        let hit2 = cache
            .lookup_locate("微信 - 文件传输助手", "点击 发送")
            .expect("expected second locate hit");
        assert_eq!(hit2.hits, 2);

        let plan_hit = cache
            .lookup_plan("inbox (0) - mail 09:15", "archive current")
            .expect("expected plan cache hit");
        assert_eq!(plan_hit.wire_steps.len(), 2);
        assert_eq!(plan_hit.hits, 1);

        let anchors = vec![
            UiaAnchor {
                id: 1,
                role: "Edit",
                name: "输入消息".into(),
                cx: 400,
                cy: 620,
            },
            UiaAnchor {
                id: 2,
                role: "Button",
                name: "发送".into(),
                cx: 880,
                cy: 660,
            },
        ];
        let matched = resolve_cached_anchor(&hit2, &anchors).expect("anchor match");
        assert_eq!(matched.id, 2);
        assert_eq!(matched.cx, 880);
    }

    #[test]
    fn mark_stale_immediately_blocks_dirty_locate_and_plan_cache() {
        let mut cache = SelfHealingTaskCache::new();
        cache.record_or_heal_locate("Notepad", "点保存", "Button", "保存", 120, 45);
        cache.record_or_heal_plan("Notepad", "保存并关闭", vec!["hotkey ctrl+s".into()]);

        assert!(cache.lookup_locate("Notepad", "点保存").is_some());
        assert!(cache.lookup_plan("Notepad", "保存并关闭").is_some());

        cache.mark_locate_stale("  notepad (1) ", "点保存");
        cache.mark_plan_stale("notepad 12:00", "  保存并关闭 ");

        assert!(cache.lookup_locate("Notepad", "点保存").is_none());
        assert!(cache.lookup_plan("Notepad", "保存并关闭").is_none());
    }

    #[test]
    fn record_or_heal_overwrites_stale_entries_in_place_and_roundtrips_disk() {
        let mut cache = SelfHealingTaskCache::new();
        cache.record_or_heal_locate("Settings", "切换深色模式", "CheckBox", "旧开关", 300, 200);
        cache.mark_locate_stale("Settings", "切换深色模式");
        assert!(cache.lookup_locate("Settings", "切换深色模式").is_none());

        // Heal in-place after UI redesign changed control role/label/coordinates
        cache.record_or_heal_locate("Settings", "切换深色模式", "Button", "深色主题", 640, 360);
        assert!(cache.stale_locate_keys.is_empty());
        assert_eq!(cache.locate_entries.len(), 1);

        let healed = cache
            .lookup_locate("settings", "切换深色模式")
            .expect("healed locate entry must hit");
        assert_eq!(healed.role, "Button");
        assert_eq!(healed.label, "深色主题");
        assert_eq!(healed.rel_x_milli, 640);
        assert_eq!(healed.rel_y_milli, 360);
        assert_eq!(healed.hits, 1);

        // Add a second stale plan entry and verify disk roundtrip preserves both entries & stale flags
        cache.record_or_heal_plan("Settings", "重置网络", vec!["click @u8".into()]);
        cache.mark_plan_stale("Settings", "重置网络");

        let tmp_path = std::env::temp_dir().join(format!(
            "yu_island_task_cache_test_{}.json",
            std::process::id()
        ));
        cache
            .save_to_disk(&tmp_path)
            .expect("save task cache to temp file");

        let loaded = SelfHealingTaskCache::load_from_disk(&tmp_path);
        let _ = fs::remove_file(&tmp_path);

        let mut loaded = loaded;
        let persisted_hit = loaded
            .lookup_locate("Settings", "切换深色模式")
            .expect("persisted healed entry must hit");
        assert_eq!(persisted_hit.label, "深色主题");
        assert_eq!(persisted_hit.hits, 2);
        assert!(loaded.lookup_plan("Settings", "重置网络").is_none());

        let def_path = default_task_cache_path();
        assert_eq!(
            def_path.file_name().and_then(|n| n.to_str()),
            Some("task_cache.json")
        );
    }
}
