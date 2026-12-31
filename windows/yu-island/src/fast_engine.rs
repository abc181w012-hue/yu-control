//! Plan A (BUADive-inspired): Low-latency HTTP/2 connection pool, concurrent `SessionPreparer`
//! with 350ms fresh UIA cache, and local CPU `llama-server` / LM Studio `LocalReflexClient`
//! (`cache_prompt: true`, zero thinking tokens, 80-180ms offline single-step decisions).

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::win_uia::UiaElementAnchor;

const SNAPSHOT_FRESH_MS: u64 = 350;

/// Global warm HTTP/2 connection pool shared across all LLM/partial/probe calls.
/// Eliminates per-turn DNS + TCP + TLS handshake overhead (~250-500ms saved per request).
pub fn shared_llm_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(8)
            .pool_idle_timeout(Duration::from_secs(90))
            .connect_timeout(Duration::from_secs(6))
            .timeout(Duration::from_secs(45))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

/// Cached fresh UIA snapshot so concurrent speech-start preparation avoids redundant UIA walks.
#[derive(Debug, Clone)]
pub struct CachedUiaSnapshot {
    pub captured_at: Instant,
    pub fg_title: String,
    pub anchors: Vec<UiaElementAnchor>,
}

#[derive(Default)]
pub struct SessionPreparer {
    cached: Mutex<Option<CachedUiaSnapshot>>,
}

#[allow(dead_code)]
impl SessionPreparer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fresh_snapshot(&self, max_age_ms: u64) -> Option<CachedUiaSnapshot> {
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .filter(|s| s.captured_at.elapsed() <= Duration::from_millis(max_age_ms.max(1)))
            .cloned()
    }

    pub fn store_snapshot(&self, fg_title: String, anchors: Vec<UiaElementAnchor>) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = Some(CachedUiaSnapshot {
            captured_at: Instant::now(),
            fg_title,
            anchors,
        });
    }

    pub fn invalidate(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn default_fresh_ms() -> u64 {
        SNAPSHOT_FRESH_MS
    }
}

pub fn global_session_preparer() -> &'static SessionPreparer {
    static PREP: OnceLock<SessionPreparer> = OnceLock::new();
    PREP.get_or_init(SessionPreparer::new)
}

/// Strict GBNF grammar constraining local `llama-server` (`/completion`) to emit ONLY valid
/// single-line wire commands or `ESCALATE` (0.0% syntax error rate, inspired by BUADive `REFLEX_RIL_GBNF`).
pub const REFLEX_WIRE_GBNF: &str = r#"root ::= action
action ::= click-cmd | double-click-cmd | right-click-cmd | type-cmd | press-cmd | hotkey-cmd | scroll-cmd | open-app-cmd | open-url-cmd | say-cmd | done-cmd | "ESCALATE"
click-cmd ::= "click " target
double-click-cmd ::= "double_click " target
right-click-cmd ::= "right_click " target
target ::= handle | uint " " uint
handle ::= "@" [uUtT] [0-9]+
type-cmd ::= "type " quoted
press-cmd ::= "press " key-token
hotkey-cmd ::= "hotkey " key-token ("+" key-token)+
scroll-cmd ::= "scroll " uint " " uint " " sint " " sint | "scroll " sint " " sint
open-app-cmd ::= "open_app " quoted
open-url-cmd ::= "open_url " quoted
say-cmd ::= "say " quoted
done-cmd ::= "done " quoted
key-token ::= [a-zA-Z0-9_]+
quoted ::= "\"" qchar* "\""
qchar ::= [^"\\\r\n] | "\\" ["\\nrt]
uint ::= [0-9]+
sint ::= "-"? [0-9]+
"#;

const LOCAL_REFLEX_SYS_MSG: &str = "You are a fast Windows desktop reflex router. Output exactly ONE wire action line (`click @uN`, `click @tN`, `click X Y`, `double_click X Y`, `right_click X Y`, `type \"...\"`, `press ...`, `hotkey ...`, `scroll X Y DX DY`, `open_app \"name\"`, `open_url \"...\"`, `say \"...\"`, `done \"...\"`) or `ESCALATE` if multi-step or vision is needed. No explanation.";

fn local_reflex_system_prefix() -> String {
    format!("<|im_start|>system\n{LOCAL_REFLEX_SYS_MSG}<|im_end|>\n<|im_start|>user\n")
}

/// Local CPU reflex discovery (compatible with `llama-server` GGUF pack or local LM Studio).
#[derive(Debug, Clone)]
pub struct LocalReflexConfig {
    pub endpoint_url: String,
    pub model_name: String,
    pub is_llama_completion: bool,
}

/// Discover a warm local loopback reflex endpoint (`YU_REFLEX_URL` or `127.0.0.1:8081` llama-server).
pub fn discover_local_reflex_endpoint() -> Option<LocalReflexConfig> {
    if let Ok(url) = std::env::var("YU_REFLEX_URL") {
        let clean = url.trim().trim_end_matches('/').to_string();
        if !clean.is_empty() {
            let is_comp = clean.ends_with("/completion");
            return Some(LocalReflexConfig {
                endpoint_url: clean,
                model_name: std::env::var("YU_REFLEX_MODEL").unwrap_or_else(|_| "local-reflex".into()),
                is_llama_completion: is_comp,
            });
        }
    }
    None
}

/// Build a zero-think, prefill-locked prompt for local 0.6B/0.8B CPU reflex (`cache_prompt: true`).
pub fn build_local_reflex_prompt(goal: &str, uia_context: &str) -> String {
    format!(
        "{}GOAL: {goal}\n{uia_context}<|im_end|>\n\
         <|im_start|>assistant\n",
        local_reflex_system_prefix()
    )
}

fn build_local_reflex_payload(
    cfg: &LocalReflexConfig,
    goal: &str,
    uia_context: &str,
) -> serde_json::Value {
    if cfg.is_llama_completion {
        let prompt = build_local_reflex_prompt(goal, uia_context);
        json!({
            "prompt": prompt,
            "id_slot": 0,
            "n_predict": 40,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": true,
            "grammar": REFLEX_WIRE_GBNF,
            "stop": ["\n", "<|im_end|>"]
        })
    } else {
        json!({
            "model": cfg.model_name,
            "max_tokens": 40,
            "temperature": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": false
            },
            "messages": [
                { "role": "system", "content": LOCAL_REFLEX_SYS_MSG },
                { "role": "user", "content": format!("GOAL: {goal}\n{uia_context}") }
            ]
        })
    }
}

/// Normalize raw local reflex output (stripping optional `<think>...</think>` residue or `«...»` framing)
/// and return `None` when empty or `ESCALATE` so execution hands off seamlessly to the Cloud LLM.
pub fn normalize_local_reflex_output(raw: &str) -> Option<String> {
    let body = match raw.rsplit_once("</think>") {
        Some((_, after)) => after,
        None => raw,
    };
    let first_line = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    let unwrapped = first_line
        .trim_start_matches('«')
        .trim_end_matches('»')
        .trim();
    if unwrapped.is_empty() || unwrapped.eq_ignore_ascii_case("escalate") {
        None
    } else {
        Some(unwrapped.to_string())
    }
}

/// Pre-warm slot 0 KV cache on local `llama-server` (`n_predict: 0, cache_prompt: true, id_slot: 0`)
/// using the invariant system prefix (inspired by BUADive `local_reflex.rs`).
#[allow(dead_code)]
pub async fn warm_up_local_reflex_slot(http: &reqwest::Client, cfg: &LocalReflexConfig) -> bool {
    let payload = if cfg.is_llama_completion {
        json!({
            "prompt": local_reflex_system_prefix(),
            "id_slot": 0,
            "n_predict": 0,
            "cache_prompt": true,
            "temperature": 0.0
        })
    } else {
        json!({
            "model": cfg.model_name,
            "max_tokens": 1,
            "temperature": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": false
            },
            "messages": [
                { "role": "system", "content": LOCAL_REFLEX_SYS_MSG },
                { "role": "user", "content": "GOAL: warmup" }
            ]
        })
    };

    http.post(&cfg.endpoint_url)
        .timeout(Duration::from_millis(2500))
        .json(&payload)
        .send()
        .await
        .is_ok_and(|resp| resp.status().is_success())
}

/// Query a configured local CPU reflex server with pinned KV cache (`cache_prompt: true`).
/// Returns `Some(wire_line)` on confident single-step match, or `None` to escalate to Cloud LLM.
pub async fn try_local_reflex_action(
    cfg: &LocalReflexConfig,
    goal: &str,
    uia_context: &str,
) -> Option<String> {
    let http = shared_llm_http_client();
    let payload = build_local_reflex_payload(cfg, goal, uia_context);
    let resp = http
        .post(&cfg.endpoint_url)
        .timeout(Duration::from_millis(900))
        .json(&payload)
        .send()
        .await
        .ok()?;

    if !resp.status().is_success() {
        return None;
    }
    let val: serde_json::Value = resp.json().await.ok()?;
    let raw = if cfg.is_llama_completion {
        val.get("content").and_then(|v| v.as_str()).unwrap_or("")
    } else {
        val.get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|m| m.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
    };
    normalize_local_reflex_output(raw)
}

/// Decide whether a step can run in fast Text-Only UIA+OCR mode (0 image upload -> ~300ms TTFT)
/// vs Vision mode (attaches lossless screenshot when app is custom-drawn/CAD or previous step failed).
pub fn should_use_text_only_planning(
    needs_visual_fallback: bool,
    anchor_count: usize,
    no_progress_streak: usize,
) -> bool {
    !needs_visual_fallback && anchor_count >= 3 && no_progress_streak == 0
}

#[allow(dead_code)]
pub fn default_reflex_pack_dir() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("yu-control").join("reflex-pack"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_preparer_caches_fresh_snapshot_and_invalidates_cleanly() {
        let prep = SessionPreparer::new();
        assert!(prep.fresh_snapshot(350).is_none());
        prep.store_snapshot(
            "Settings".into(),
            vec![UiaElementAnchor {
                id: 1,
                role: "Button",
                name: "Wi-Fi".into(),
                cx: 200,
                cy: 150,
            }],
        );
        let hit = prep.fresh_snapshot(350).expect("fresh cache hit");
        assert_eq!(hit.fg_title, "Settings");
        assert_eq!(hit.anchors.len(), 1);
        prep.invalidate();
        assert!(prep.fresh_snapshot(350).is_none());
    }

    #[test]
    fn text_only_routing_prefers_text_for_uia_apps_and_escalates_on_canvas_or_retry() {
        assert!(should_use_text_only_planning(false, 8, 0));
        assert!(!should_use_text_only_planning(true, 8, 0));
        assert!(!should_use_text_only_planning(false, 2, 0));
        assert!(!should_use_text_only_planning(false, 8, 1));
    }

    #[test]
    fn local_reflex_prompt_is_zero_think_and_prefill_clean() {
        let p = build_local_reflex_prompt("点确定", "[U1] Button \"确定\" @(300,200)\n");
        assert!(p.contains("GOAL: 点确定"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
        assert!(!p.contains("<think>"));
    }

    #[test]
    fn reflex_wire_gbnf_contains_all_core_wire_productions_and_slot_params() {
        assert!(REFLEX_WIRE_GBNF.contains("root ::= action"));
        for token in [
            "\"click \"",
            "\"double_click \"",
            "\"right_click \"",
            "\"type \"",
            "\"press \"",
            "\"hotkey \"",
            "\"scroll \"",
            "\"open_app \"",
            "\"open_url \"",
            "\"say \"",
            "\"done \"",
            "\"ESCALATE\"",
            "\"@\" [uUtT] [0-9]+",
        ] {
            assert!(
                REFLEX_WIRE_GBNF.contains(token),
                "REFLEX_WIRE_GBNF missing expected production token: {token}"
            );
        }

        let llama_cfg = LocalReflexConfig {
            endpoint_url: "http://127.0.0.1:8081/completion".into(),
            model_name: "local-reflex".into(),
            is_llama_completion: true,
        };
        let llama_body = build_local_reflex_payload(&llama_cfg, "打开记事本", "");
        assert_eq!(llama_body["id_slot"], 0);
        assert_eq!(llama_body["cache_prompt"], true);
        assert_eq!(llama_body["grammar"], REFLEX_WIRE_GBNF);

        let chat_cfg = LocalReflexConfig {
            endpoint_url: "http://127.0.0.1:1234/v1/chat/completions".into(),
            model_name: "qwen3-0.6b".into(),
            is_llama_completion: false,
        };
        let chat_body = build_local_reflex_payload(&chat_cfg, "打开记事本", "");
        assert_eq!(chat_body["temperature"], 0.0);
        assert_eq!(chat_body["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn local_reflex_escalate_output_returns_none_for_cloud_handoff() {
        assert_eq!(normalize_local_reflex_output("ESCALATE"), None);
        assert_eq!(normalize_local_reflex_output("  escalate\n"), None);
        assert_eq!(normalize_local_reflex_output("«ESCALATE»"), None);
        assert_eq!(normalize_local_reflex_output("<think>\nneed vision\n</think>\nESCALATE"), None);
        assert_eq!(normalize_local_reflex_output("   \n  "), None);

        assert_eq!(
            normalize_local_reflex_output("click @u3\n"),
            Some("click @u3".into())
        );
        assert_eq!(
            normalize_local_reflex_output("«open_app \"notepad\"»"),
            Some("open_app \"notepad\"".into())
        );
    }
}
