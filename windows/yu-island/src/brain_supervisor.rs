use std::env;
use std::fs::{self, File, OpenOptions};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

pub struct BrainSupervisor {
    pub port: u16,
    pub repo_root: PathBuf,
    pub data_dir: PathBuf,
    owned_flag: Mutex<bool>,
    child: Mutex<Option<Child>>,
}

impl BrainSupervisor {
    pub fn new(port: u16, adopt_requested: bool) -> Self {
        let data_dir = resolve_user_data_dir();
        let logs_dir = data_dir.join("logs");
        let _ = fs::create_dir_all(&logs_dir);
        rotate_log_if_needed(&logs_dir.join("brain.log"));
        rotate_log_if_needed(&logs_dir.join("island.log"));

        let handoff = logs_dir.join(".admin_handoff");
        let mut adopted = false;
        if adopt_requested || handoff.exists() {
            let _ = fs::remove_file(&handoff);
            adopted = true;
        }

        Self {
            port,
            repo_root: resolve_repo_root(),
            data_dir,
            owned_flag: Mutex::new(adopted),
            child: Mutex::new(None),
        }
    }

    pub fn health_url(&self) -> String {
        format!("http://127.0.0.1:{}/health", self.port)
    }

    pub fn config_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1/config", self.port)
    }

    pub fn shutdown_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1/shutdown", self.port)
    }

    pub fn ws_url(&self) -> String {
        format!("ws://127.0.0.1:{}/v1/session", self.port)
    }

    pub fn handoff_marker_path(&self) -> PathBuf {
        self.data_dir.join("logs").join(".admin_handoff")
    }

    pub async fn is_healthy(&self, client: &reqwest::Client) -> bool {
        match client
            .get(self.health_url())
            .timeout(Duration::from_millis(800))
            .send()
            .await
        {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        }
    }

    pub async fn ensure_brain_running(&self, client: &reqwest::Client, dry_run: bool) -> Result<(), String> {
        if self.is_healthy(client).await {
            return Ok(());
        }

        let py = resolve_python_exe(&self.repo_root)
            .ok_or_else(|| format!("Python runtime not found under {}", self.repo_root.display()))?;
        let logs_dir = self.data_dir.join("logs");
        let _ = fs::create_dir_all(&logs_dir);
        let log_path = logs_dir.join("brain.log");
        let stdout_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("Failed to open brain.log: {e}"))?;
        let stderr_file = stdout_file
            .try_clone()
            .map_err(|e| format!("Failed to clone brain.log handle: {e}"))?;

        let mut cmd = Command::new(&py);
        cmd.current_dir(&self.repo_root)
            .arg("-m")
            .arg("skydive_agent.cli")
            .arg("serve")
            .arg("--config")
            .arg("config.toml")
            .arg("--target")
            .arg("windows")
            .arg("--port")
            .arg(self.port.to_string())
            .env("PYTHONUNBUFFERED", "1")
            .env("NO_PROXY", "127.0.0.1,localhost,::1")
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file))
            .creation_flags(CREATE_NO_WINDOW);

        if dry_run {
            cmd.arg("--dry-run");
        }

        let spawned = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn Python Brain ({}): {e}", py.display()))?;

        {
            let mut guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(spawned);
            *self.owned_flag.lock().unwrap_or_else(|e| e.into_inner()) = true;
        }

        let deadline = Instant::now() + Duration::from_secs(45);
        while Instant::now() < deadline {
            if self.is_healthy(client).await {
                return Ok(());
            }
            {
                let mut guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ch) = guard.as_mut() {
                    if let Ok(Some(status)) = ch.try_wait() {
                        return Err(format!("Brain exited prematurely with status {status}"));
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        Err("Brain did not become healthy within 45s".to_string())
    }

    pub fn write_admin_handoff_marker(&self) {
        let path = self.handoff_marker_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = File::create(path);
    }

    pub async fn shutdown_if_owned(&self, client: &reqwest::Client, session_id: Option<&str>) {
        let owned = *self.owned_flag.lock().unwrap_or_else(|e| e.into_inner());
        if !owned || self.handoff_marker_path().exists() {
            return;
        }
        let mut body = serde_json::json!({ "force": false });
        if let Some(sid) = session_id {
            if !sid.is_empty() {
                body["exclude_session"] = serde_json::Value::String(sid.to_string());
            }
        }
        let _ = client
            .post(self.shutdown_url())
            .timeout(Duration::from_millis(1200))
            .json(&body)
            .send()
            .await;

        let mut child_opt = self.child.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(ref mut ch) = child_opt {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if let Ok(Some(_)) = ch.try_wait() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            let _ = ch.kill();
        }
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

fn resolve_repo_root() -> PathBuf {
    if let Ok(explicit) = env::var("YUCONTROL_ROOT") {
        let p = PathBuf::from(explicit);
        if p.join("config.toml").is_file() {
            return p;
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            if dir.join("config.toml").is_file() && dir.join("src").is_dir() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        while let Some(dir) = cur {
            if dir.join("config.toml").is_file() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
        return cwd;
    }
    PathBuf::from(".")
}

fn resolve_python_exe(repo_root: &Path) -> Option<PathBuf> {
    let candidates = [
        repo_root.join(".venv").join("Scripts").join("python.exe"),
        repo_root.join("python").join("python.exe"),
        repo_root.join("venv").join("Scripts").join("python.exe"),
    ];
    candidates.into_iter().find(|cand| cand.is_file())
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
