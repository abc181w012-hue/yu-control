use std::env;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

pub struct BrainSupervisor {
    pub data_dir: PathBuf,
}

impl BrainSupervisor {
    pub fn new(_port: u16, adopt_requested: bool) -> Self {
        let data_dir = resolve_user_data_dir();
        let logs_dir = data_dir.join("logs");
        let _ = fs::create_dir_all(&logs_dir);
        rotate_log_if_needed(&logs_dir.join("island.log"));
        rotate_log_if_needed(&logs_dir.join("rust_voice.log"));

        let handoff = logs_dir.join(".admin_handoff");
        if adopt_requested || handoff.exists() {
            let _ = fs::remove_file(&handoff);
        }

        Self { data_dir }
    }

    pub fn handoff_marker_path(&self) -> PathBuf {
        self.data_dir.join("logs").join(".admin_handoff")
    }

    pub fn write_admin_handoff_marker(&self) {
        let path = self.handoff_marker_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = File::create(path);
    }
}

fn resolve_user_data_dir() -> PathBuf {
    if let Ok(local) = env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("MiniSkydive");
        }
    }
    if let Ok(profile) = env::var("USERPROFILE") {
        return PathBuf::from(profile)
            .join("AppData")
            .join("Local")
            .join("MiniSkydive");
    }
    PathBuf::from(".")
}

fn rotate_log_if_needed(path: &Path) {
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() > MAX_LOG_BYTES {
            let backup = path.with_extension("log.1");
            let _ = fs::remove_file(&backup);
            let _ = fs::rename(path, backup);
        }
    }
}
