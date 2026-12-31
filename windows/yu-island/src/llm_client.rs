use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static THINK_OVERRIDE_FALLBACK_CACHE: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
static LEAKED_THINKING_KEYS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn think_fallback_cache() -> &'static Mutex<HashSet<String>> {
    THINK_OVERRIDE_FALLBACK_CACHE.get_or_init(|| Mutex::new(HashSet::new()))
}

fn leaked_thinking_keys() -> &'static Mutex<HashSet<String>> {
    LEAKED_THINKING_KEYS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Stable cache key (`endpoint_url|model`) for HTTP 400 zero-thinking downgrade cache.
pub fn think_fallback_cache_key(cfg: &DirectLlmConfig) -> String {
    format!("{}|{}", cfg.endpoint_url(), cfg.model.trim())
}

/// Returns true if config points to DeepSeek's Anthropic-compatible gateway (`api.deepseek.com` + `/anthropic`).
pub fn is_deepseek_anthropic_endpoint(cfg: &DirectLlmConfig) -> bool {
    cfg.is_anthropic_protocol() && cfg.base_url.to_ascii_lowercase().contains("api.deepseek.com")
}

/// Convert a DeepSeek `/anthropic` base URL (or full endpoint) into OpenAI-compatible `/v1/chat/completions`.
pub fn deepseek_anthropic_to_openai_endpoint(base_url: &str) -> Option<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let low = trimmed.to_ascii_lowercase();
    if !low.contains("api.deepseek.com") || !low.contains("/anthropic") {
        return None;
    }
    let idx = low.find("/anthropic")?;
    let prefix = trimmed[..idx].trim_end_matches('/');
    Some(format!("{prefix}/v1/chat/completions"))
}

fn has_leaked_thinking(cfg: &DirectLlmConfig) -> bool {
    let key = think_fallback_cache_key(cfg);
    leaked_thinking_keys()
        .lock()
        .map(|set| set.contains(&key))
        .unwrap_or(false)
}

fn mark_leaked_thinking(cfg: &DirectLlmConfig) -> bool {
    let key = think_fallback_cache_key(cfg);
    leaked_thinking_keys()
        .lock()
        .map(|mut set| set.insert(key))
        .unwrap_or(false)
}

fn should_skip_think_override(cfg: &DirectLlmConfig) -> bool {
    let key = think_fallback_cache_key(cfg);
    think_fallback_cache()
        .lock()
        .map(|set| set.contains(&key))
        .unwrap_or(false)
}

fn mark_skip_think_override(cfg: &DirectLlmConfig) -> bool {
    let key = think_fallback_cache_key(cfg);
    think_fallback_cache()
        .lock()
        .map(|mut set| set.insert(key))
        .unwrap_or(false)
}

/// Apply multi-vendor zero-thinking parameters (and Anthropic ephemeral prompt caching).
/// When `skip_think_override` is true (e.g. after an HTTP 400 fallback), leaves `body` untouched.
pub fn apply_zero_think_params(
    cfg: &DirectLlmConfig,
    body: &mut Value,
    is_anthropic: bool,
    skip_think_override: bool,
) {
    if skip_think_override {
        return;
    }
    let Some(obj) = body.as_object_mut() else {
        return;
    };

    if is_anthropic {
        obj.insert("thinking".into(), json!({ "type": "disabled" }));
        if let Some(sys_str) = obj.get("system").and_then(Value::as_str).map(str::to_string) {
            if !sys_str.is_empty() {
                obj.insert(
                    "system".into(),
                    json!([{
                        "type": "text",
                        "text": sys_str,
                        "cache_control": { "type": "ephemeral" }
                    }]),
                );
            }
        }
        return;
    }

    let url_low = cfg.base_url.to_ascii_lowercase();
    let model_low = cfg.model.to_ascii_lowercase();

    let is_local = url_low.contains("127.0.0.1")
        || url_low.contains("localhost")
        || url_low.contains("::1")
        || url_low.contains("ollama")
        || url_low.contains("lmstudio")
        || url_low.contains("lm-studio");
    let is_deepseek = url_low.contains("deepseek") || model_low.contains("deepseek");
    let is_gemini = url_low.contains("generativelanguage.googleapis.com")
        || url_low.contains("gemini")
        || model_low.contains("gemini");

    if is_local {
        obj.insert(
            "chat_template_kwargs".into(),
            json!({ "enable_thinking": false }),
        );
    } else if is_deepseek {
        obj.insert("thinking".into(), json!({ "type": "disabled" }));
    } else if is_gemini {
        obj.insert("reasoning_effort".into(), json!("none"));
    } else {
        obj.insert("reasoning_effort".into(), json!("none"));
    }
}

#[derive(Debug, Clone)]
pub struct DirectLlmConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: String,
}

impl DirectLlmConfig {
    pub fn from_settings(settings: &serde_json::Map<String, Value>) -> Option<Self> {
        let base_url = settings
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let model = settings
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let api_key = settings
            .get("token")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if base_url.is_empty() || model.is_empty() || api_key.is_empty() {
            return None;
        }
        Some(Self {
            base_url,
            model,
            api_key,
        })
    }

    pub fn is_anthropic_protocol(&self) -> bool {
        self.base_url.to_ascii_lowercase().contains("anthropic")
    }

    pub fn endpoint_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if self.is_anthropic_protocol() {
            if base.ends_with("/v1/messages") {
                base.to_string()
            } else if base.ends_with("/v1") {
                format!("{base}/messages")
            } else {
                format!("{base}/v1/messages")
            }
        } else if base.ends_with("/chat/completions") {
            base.to_string()
        } else if base.ends_with("/v1") {
            format!("{base}/chat/completions")
        } else {
            format!("{base}/v1/chat/completions")
        }
    }
}

#[allow(dead_code)]
pub async fn direct_chat_reply(
    http: &reqwest::Client,
    cfg: &DirectLlmConfig,
    user_text: &str,
) -> Result<String, String> {
    let url = cfg.endpoint_url();
    if cfg.is_anthropic_protocol() {
        let body = json!({
            "model": cfg.model,
            "max_tokens": 512,
            "system": "你是 鱼control 桌面伴侣的直连模式助手，请用简洁中文直接回答用户问题。",
            "messages": [{ "role": "user", "content": user_text }]
        });
        let resp = http
            .post(&url)
            .header("x-api-key", &cfg.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Direct Anthropic request failed: {e}"))?;
        let val: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid Anthropic JSON: {e}"))?;
        return extract_anthropic_text(&val)
            .ok_or_else(|| format!("Unexpected Anthropic response: {val}"));
    }

    let body = json!({
        "model": cfg.model,
        "max_tokens": 512,
        "messages": [
            { "role": "system", "content": "你是 鱼control 桌面伴侣的直连模式助手，请用简洁中文直接回答用户问题。" },
            { "role": "user", "content": user_text }
        ]
    });
    let resp = http
        .post(&url)
        .bearer_auth(&cfg.api_key)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Direct OpenAI request failed: {e}"))?;
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid OpenAI JSON: {e}"))?;
    extract_openai_text(&val).ok_or_else(|| format!("Unexpected OpenAI response: {val}"))
}

/// Fast text-only streaming action planner (0 image upload -> ~250-350ms TTFT on Flash models).
pub async fn stream_text_only_actions<F>(
    http: &reqwest::Client,
    cfg: &DirectLlmConfig,
    system_prompt: &str,
    user_text: &str,
    mut on_line: F,
) -> Result<String, String>
where
    F: FnMut(String),
{
    let mut url = cfg.endpoint_url();
    let mut is_anthropic = cfg.is_anthropic_protocol();
    let mut max_tokens: u32 = 180;
    let mut skip_think = should_skip_think_override(cfg);

    if is_deepseek_anthropic_endpoint(cfg) && has_leaked_thinking(cfg) {
        if let Some(oa_url) = deepseek_anthropic_to_openai_endpoint(&cfg.base_url) {
            url = oa_url;
            is_anthropic = false;
            max_tokens = 1024;
        }
    }

    let mut thinking_retried = false;
    loop {
        let mut body = if is_anthropic {
            json!({
                "model": cfg.model,
                "max_tokens": max_tokens,
                "stream": true,
                "system": system_prompt,
                "messages": [{ "role": "user", "content": user_text }]
            })
        } else {
            json!({
                "model": cfg.model,
                "max_tokens": max_tokens,
                "stream": true,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_text }
                ]
            })
        };
        apply_zero_think_params(cfg, &mut body, is_anthropic, skip_think);

        let req = if is_anthropic {
            http.post(&url)
                .header("x-api-key", &cfg.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
        } else {
            http.post(&url).bearer_auth(&cfg.api_key).json(&body)
        };

        match consume_action_sse_stream(req, is_anthropic, &mut on_line).await {
            Ok(text) => return Ok(text),
            Err(SseStreamError::Http400(_)) if !skip_think => {
                mark_skip_think_override(cfg);
                eprintln!(
                    "[ZeroThink-Fallback] HTTP 400 on {} ({}), caching downgrade and retrying once",
                    url, cfg.model
                );
                skip_think = true;
            }
            Err(SseStreamError::ThinkingSwallowedContent { thinking_chars }) if !thinking_retried => {
                thinking_retried = true;
                mark_leaked_thinking(cfg);
                if is_anthropic && is_deepseek_anthropic_endpoint(cfg) {
                    if let Some(oa_url) = deepseek_anthropic_to_openai_endpoint(&cfg.base_url) {
                        eprintln!(
                            "[DeepSeek-ThinkingLeak] {} emitted {thinking_chars} thinking chars with empty content; switching to OpenAI endpoint {}",
                            url, oa_url
                        );
                        url = oa_url;
                        is_anthropic = false;
                        max_tokens = 1024;
                        continue;
                    }
                }
                eprintln!(
                    "[ThinkingLeak-Retry] {} emitted {thinking_chars} thinking chars with empty content; bumping max_tokens to 1024",
                    url
                );
                max_tokens = 1024;
            }
            Err(SseStreamError::ThinkingSwallowedContent { thinking_chars }) => {
                return Err(format!(
                    "LLM emitted {thinking_chars} thinking chars without action content"
                ));
            }
            Err(SseStreamError::Http400(msg)) | Err(SseStreamError::Other(msg)) => {
                return Err(msg);
            }
        }
    }
}

pub async fn stream_vision_actions<F>(
    http: &reqwest::Client,
    cfg: &DirectLlmConfig,
    system_prompt: &str,
    user_text: &str,
    jpeg_bytes: &[u8],
    mut on_line: F,
) -> Result<String, String>
where
    F: FnMut(String),
{
    let mut url = cfg.endpoint_url();
    let mut is_anthropic = cfg.is_anthropic_protocol();
    let mut max_tokens: u32 = 256;
    let b64_img = B64.encode(jpeg_bytes);
    let mut skip_think = should_skip_think_override(cfg);

    if is_deepseek_anthropic_endpoint(cfg) && has_leaked_thinking(cfg) {
        if let Some(oa_url) = deepseek_anthropic_to_openai_endpoint(&cfg.base_url) {
            url = oa_url;
            is_anthropic = false;
            max_tokens = 1024;
        }
    }

    let mut thinking_retried = false;
    loop {
        let mut body = if is_anthropic {
            json!({
                "model": cfg.model,
                "max_tokens": max_tokens,
                "stream": true,
                "system": system_prompt,
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": b64_img
                            }
                        },
                        { "type": "text", "text": user_text }
                    ]
                }]
            })
        } else {
            json!({
                "model": cfg.model,
                "max_tokens": max_tokens,
                "stream": true,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    {
                        "role": "user",
                        "content": [
                            { "type": "text", "text": user_text },
                            {
                                "type": "image_url",
                                "image_url": { "url": format!("data:image/jpeg;base64,{b64_img}") }
                            }
                        ]
                    }
                ]
            })
        };
        apply_zero_think_params(cfg, &mut body, is_anthropic, skip_think);

        let req = if is_anthropic {
            http.post(&url)
                .header("x-api-key", &cfg.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
        } else {
            http.post(&url).bearer_auth(&cfg.api_key).json(&body)
        };

        match consume_action_sse_stream(req, is_anthropic, &mut on_line).await {
            Ok(text) => return Ok(text),
            Err(SseStreamError::Http400(_)) if !skip_think => {
                mark_skip_think_override(cfg);
                eprintln!(
                    "[ZeroThink-Fallback] HTTP 400 on {} ({}), caching downgrade and retrying once",
                    url, cfg.model
                );
                skip_think = true;
            }
            Err(SseStreamError::ThinkingSwallowedContent { thinking_chars }) if !thinking_retried => {
                thinking_retried = true;
                mark_leaked_thinking(cfg);
                if is_anthropic && is_deepseek_anthropic_endpoint(cfg) {
                    if let Some(oa_url) = deepseek_anthropic_to_openai_endpoint(&cfg.base_url) {
                        eprintln!(
                            "[DeepSeek-ThinkingLeak] {} emitted {thinking_chars} thinking chars with empty content; switching to OpenAI endpoint {}",
                            url, oa_url
                        );
                        url = oa_url;
                        is_anthropic = false;
                        max_tokens = 1024;
                        continue;
                    }
                }
                eprintln!(
                    "[ThinkingLeak-Retry] {} emitted {thinking_chars} thinking chars with empty content; bumping max_tokens to 1024",
                    url
                );
                max_tokens = 1024;
            }
            Err(SseStreamError::ThinkingSwallowedContent { thinking_chars }) => {
                return Err(format!(
                    "LLM emitted {thinking_chars} thinking chars without action content"
                ));
            }
            Err(SseStreamError::Http400(msg)) | Err(SseStreamError::Other(msg)) => {
                return Err(msg);
            }
        }
    }
}

enum SseStreamError {
    Http400(String),
    ThinkingSwallowedContent { thinking_chars: usize },
    Other(String),
}

/// Extract `(content_delta, thinking_delta)` from a single parsed SSE JSON payload.
pub fn extract_sse_deltas(val: &Value, is_anthropic: bool) -> (Option<&str>, Option<&str>) {
    if is_anthropic {
        let delta = val.get("delta");
        let content = delta.and_then(|d| d.get("text")).and_then(Value::as_str);
        let thinking = delta
            .and_then(|d| d.get("thinking"))
            .and_then(Value::as_str);
        (content, thinking)
    } else {
        let delta = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"));
        let content = delta
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str);
        let thinking = delta
            .and_then(|d| {
                d.get("reasoning_content")
                    .or_else(|| d.get("reasoning"))
                    .or_else(|| d.get("thinking"))
            })
            .and_then(Value::as_str);
        (content, thinking)
    }
}

async fn consume_action_sse_stream<F>(
    req: reqwest::RequestBuilder,
    is_anthropic: bool,
    on_line: &mut F,
) -> Result<String, SseStreamError>
where
    F: FnMut(String),
{
    let resp = req
        .send()
        .await
        .map_err(|e| SseStreamError::Other(format!("Stream action request failed: {e}")))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        let msg = format!("LLM HTTP {status}: {err_body}");
        if status == reqwest::StatusCode::BAD_REQUEST {
            return Err(SseStreamError::Http400(msg));
        }
        return Err(SseStreamError::Other(msg));
    }

    let mut stream = resp.bytes_stream();
    let mut sse_buf = String::new();
    let mut line_buf = String::new();
    let mut full_text = String::new();
    let stream_started = Instant::now();
    let mut thinking_chars: usize = 0;
    let mut first_content_seen = false;
    let mut stall_logged = false;

    while let Some(chunk_res) = stream.next().await {
        let chunk =
            chunk_res.map_err(|e| SseStreamError::Other(format!("SSE chunk error: {e}")))?;
        sse_buf.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(nl_idx) = sse_buf.find('\n') {
            let raw_line = sse_buf[..nl_idx].trim().to_string();
            sse_buf.drain(..=nl_idx);
            let Some(data_str) = raw_line.strip_prefix("data:") else {
                continue;
            };
            let data = data_str.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let (content_delta, thinking_delta) = extract_sse_deltas(&val, is_anthropic);
            if let Some(think_piece) = thinking_delta {
                if !think_piece.is_empty() {
                    thinking_chars += think_piece.chars().count();
                    let elapsed_ms = stream_started.elapsed().as_millis();
                    if !first_content_seen && !stall_logged && elapsed_ms >= 1500 {
                        stall_logged = true;
                        eprintln!(
                            "[Thinking-Stall] elapsed_ms={elapsed_ms} thinking_chars={thinking_chars} first_content_seen=false"
                        );
                    }
                }
            }
            if let Some(piece) = content_delta {
                if !piece.is_empty() && !first_content_seen {
                    first_content_seen = true;
                }
                full_text.push_str(piece);
                line_buf.push_str(piece);
                while let Some(pos) = line_buf.find('\n') {
                    let complete = line_buf[..pos].trim().to_string();
                    line_buf.drain(..=pos);
                    if !complete.is_empty() {
                        on_line(complete);
                    }
                }
            }
        }
    }

    let tail = line_buf.trim().to_string();
    if !tail.is_empty() {
        on_line(tail);
    }
    if full_text.trim().is_empty() && thinking_chars > 0 {
        return Err(SseStreamError::ThinkingSwallowedContent { thinking_chars });
    }
    Ok(full_text)
}

#[allow(dead_code)]
pub fn extract_openai_text(val: &Value) -> Option<String> {
    val.get("choices")?
        .as_array()?
        .first()?
        .get("message")?
        .get("content")?
        .as_str()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialistKind {
    Cad,
    Svg,
    Ppt,
    Doc,
    Excel,
}

/// Auto-discover a local specialist model hosted on LM Studio (`127.0.0.1:1234/v1/models`).
pub async fn discover_local_specialist_config(
    http: &reqwest::Client,
    kind: SpecialistKind,
) -> Option<DirectLlmConfig> {
    let resp = http
        .get("http://127.0.0.1:1234/v1/models")
        .timeout(std::time::Duration::from_millis(800))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    let ids: Vec<String> = val
        .get("data")?
        .as_array()?
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    if ids.is_empty() {
        return None;
    }
    let preferred: &[&str] = match kind {
        SpecialistKind::Cad => &["cadmium", "cad-coder", "cadquery", "qwen2.5-coder", "deepseek-coder"],
        SpecialistKind::Svg => &["omnisvg", "starvector", "star-vector", "qwen2.5-coder", "qwen2.5-vl"],
        SpecialistKind::Ppt | SpecialistKind::Doc | SpecialistKind::Excel => {
            &["qwen2.5-coder", "qwen2.5-vl", "gemma-4", "gpt-oss"]
        }
    };
    let chosen = preferred
        .iter()
        .find_map(|kw| {
            ids.iter()
                .find(|id| id.to_ascii_lowercase().contains(kw))
                .cloned()
        })?;
    Some(DirectLlmConfig {
        base_url: "http://127.0.0.1:1234/v1".into(),
        model: chosen,
        api_key: "lm-studio".into(),
    })
}

/// High-token specialist code/JSON/SVG completion supporting OpenAI, Anthropic, and local LM Studio.
pub async fn direct_specialist_completion(
    http: &reqwest::Client,
    cfg: &DirectLlmConfig,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, String> {
    // Route DeepSeek /anthropic to its OpenAI-compatible endpoint: /anthropic ignores
    // `thinking: disabled` and lets reasoning tokens consume the whole output budget.
    let effective_cfg = match (
        is_deepseek_anthropic_endpoint(cfg),
        deepseek_anthropic_to_openai_endpoint(&cfg.base_url),
    ) {
        (true, Some(openai_url)) => DirectLlmConfig {
            base_url: openai_url,
            model: cfg.model.clone(),
            api_key: cfg.api_key.clone(),
        },
        _ => cfg.clone(),
    };
    let cfg = &effective_cfg;
    let url = cfg.endpoint_url();
    let is_anthropic = cfg.is_anthropic_protocol();
    let mut skip_think = should_skip_think_override(cfg);
    let mut attempt = 0u8;
    loop {
        attempt += 1;
        let mut body = if is_anthropic {
            json!({
                "model": cfg.model,
                "max_tokens": 8192,
                "temperature": 0.2,
                "system": system_prompt,
                "messages": [{ "role": "user", "content": user_prompt }]
            })
        } else {
            json!({
                "model": cfg.model,
                "max_tokens": 8192,
                "temperature": 0.2,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            })
        };
        apply_zero_think_params(cfg, &mut body, is_anthropic, skip_think);
        let req = if is_anthropic {
            http.post(&url)
                .header("x-api-key", &cfg.api_key)
                .header("anthropic-version", "2023-06-01")
        } else {
            http.post(&url).bearer_auth(&cfg.api_key)
        };
        let resp = req
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Specialist request failed: {e}"))?;
        let status = resp.status();
        if status.as_u16() == 400 && !skip_think && attempt == 1 {
            mark_skip_think_override(cfg);
            skip_think = true;
            continue;
        }
        let val: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid specialist JSON (HTTP {status}): {e}"))?;
        let text = if is_anthropic {
            extract_anthropic_text(&val)
        } else {
            extract_openai_text(&val)
        };
        if let Some(t) = text {
            return Ok(t);
        }
        return Err(format!(
            "Specialist returned no content (HTTP {status}, finish_reason={})",
            val.pointer("/choices/0/finish_reason")
                .or_else(|| val.get("stop_reason"))
                .and_then(Value::as_str)
                .unwrap_or("?")
        ));
    }
}

#[allow(dead_code)]
pub fn extract_anthropic_text(val: &Value) -> Option<String> {
    let blocks = val.get("content")?.as_array()?;
    let joined: Vec<&str> = blocks
        .iter()
        .filter_map(|b| {
            if b.get("type").and_then(Value::as_str) == Some("text") {
                b.get("text").and_then(Value::as_str)
            } else {
                None
            }
        })
        .collect();
    let text = joined.join("\n").trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Supported API wire protocols for one-click endpoint auto-probing (inspired by SayHand probe.rs).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiProtocolKind {
    OpenAiResponses,
    OpenAiChatCompletions,
    AnthropicMessages,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndpointProbeCandidate {
    pub protocol: ApiProtocolKind,
    pub url: String,
}

/// Build ordered protocol probe candidates for any user-supplied base URL.
#[allow(dead_code)]
pub fn build_protocol_probe_candidates(base_url: &str) -> Vec<EndpointProbeCandidate> {
    let clean = base_url.trim().trim_end_matches('/');
    if clean.is_empty() {
        return Vec::new();
    }
    let low = clean.to_ascii_lowercase();
    let anthropic_first = low.contains("anthropic") || low.ends_with("/messages");
    let anthropic_url = if low.ends_with("/messages") {
        clean.to_string()
    } else if low.ends_with("/v1") {
        format!("{clean}/messages")
    } else {
        format!("{clean}/v1/messages")
    };
    let chat_url = if low.ends_with("/chat/completions") {
        clean.to_string()
    } else if low.ends_with("/v1") {
        format!("{clean}/chat/completions")
    } else {
        format!("{clean}/v1/chat/completions")
    };
    let resp_url = if low.ends_with("/responses") {
        clean.to_string()
    } else if low.ends_with("/v1") {
        format!("{clean}/responses")
    } else {
        format!("{clean}/v1/responses")
    };

    if anthropic_first {
        vec![
            EndpointProbeCandidate {
                protocol: ApiProtocolKind::AnthropicMessages,
                url: anthropic_url,
            },
            EndpointProbeCandidate {
                protocol: ApiProtocolKind::OpenAiChatCompletions,
                url: chat_url,
            },
            EndpointProbeCandidate {
                protocol: ApiProtocolKind::OpenAiResponses,
                url: resp_url,
            },
        ]
    } else {
        vec![
            EndpointProbeCandidate {
                protocol: ApiProtocolKind::OpenAiChatCompletions,
                url: chat_url,
            },
            EndpointProbeCandidate {
                protocol: ApiProtocolKind::OpenAiResponses,
                url: resp_url,
            },
            EndpointProbeCandidate {
                protocol: ApiProtocolKind::AnthropicMessages,
                url: anthropic_url,
            },
        ]
    }
}

/// Classify whether an HTTP probe response confirms protocol compatibility (non-404/405 + protocol shape).
#[allow(dead_code)]
pub fn classify_probe_response(protocol: ApiProtocolKind, status: u16, body: &str) -> bool {
    if status == 404 || status == 405 || status == 0 {
        return false;
    }
    if (200..300).contains(&status) {
        return true;
    }
    let low = body.to_ascii_lowercase();
    match protocol {
        ApiProtocolKind::AnthropicMessages => {
            low.contains("anthropic") || low.contains("invalid_request_error") || low.contains("x-api-key")
        }
        ApiProtocolKind::OpenAiResponses => {
            low.contains("response") || low.contains("input") || low.contains("invalid_api_key")
        }
        ApiProtocolKind::OpenAiChatCompletions => {
            low.contains("messages") || low.contains("model") || low.contains("invalid_api_key")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        apply_zero_think_params, build_protocol_probe_candidates, classify_probe_response,
        extract_anthropic_text, extract_openai_text, extract_sse_deltas, mark_skip_think_override,
        should_skip_think_override, think_fallback_cache_key, ApiProtocolKind, DirectLlmConfig,
    };
    use serde_json::json;

    #[test]
    fn endpoint_url_resolves_openai_and_anthropic_protocols() {
        let ds = DirectLlmConfig {
            base_url: "https://api.deepseek.com/anthropic".into(),
            model: "deepseek-chat".into(),
            api_key: "sk-demo".into(),
        };
        assert!(ds.is_anthropic_protocol());
        assert_eq!(ds.endpoint_url(), "https://api.deepseek.com/anthropic/v1/messages");

        let oa = DirectLlmConfig {
            base_url: "https://api.openai.com/v1".into(),
            model: "gpt-4o-mini".into(),
            api_key: "sk-demo".into(),
        };
        assert!(!oa.is_anthropic_protocol());
        assert_eq!(oa.endpoint_url(), "https://api.openai.com/v1/chat/completions");
    }

    #[test]
    fn extractors_parse_standard_payloads() {
        let oa = json!({"choices": [{"message": {"content": "你好"}}]});
        assert_eq!(extract_openai_text(&oa).as_deref(), Some("你好"));

        let an = json!({"content": [{"type": "text", "text": "收到"}]});
        assert_eq!(extract_anthropic_text(&an).as_deref(), Some("收到"));
    }

    #[test]
    fn protocol_probe_orders_candidates_and_classifies_responses() {
        let an_cands = build_protocol_probe_candidates("https://api.deepseek.com/anthropic");
        assert_eq!(an_cands.len(), 3);
        assert_eq!(an_cands[0].protocol, ApiProtocolKind::AnthropicMessages);
        assert_eq!(an_cands[0].url, "https://api.deepseek.com/anthropic/v1/messages");

        let oa_cands = build_protocol_probe_candidates("https://api.openai.com/v1");
        assert_eq!(oa_cands[0].protocol, ApiProtocolKind::OpenAiChatCompletions);
        assert_eq!(oa_cands[1].protocol, ApiProtocolKind::OpenAiResponses);
        assert_eq!(oa_cands[1].url, "https://api.openai.com/v1/responses");

        assert!(classify_probe_response(ApiProtocolKind::OpenAiChatCompletions, 200, "{}"));
        assert!(!classify_probe_response(ApiProtocolKind::OpenAiResponses, 404, "not found"));
        assert!(classify_probe_response(
            ApiProtocolKind::AnthropicMessages,
            400,
            r#"{"type":"error","error":{"type":"invalid_request_error"}}"#
        ));
    }

    #[test]
    fn zero_think_matrix_applies_vendor_specific_params_and_respects_skip() {
        // 1) Anthropic: disabled thinking + ephemeral cache_control block
        let an_cfg = DirectLlmConfig {
            base_url: "https://api.anthropic.com/v1".into(),
            model: "claude-sonnet-4".into(),
            api_key: "sk-ant".into(),
        };
        let mut an_body = json!({"model": "claude-sonnet-4", "system": "sys prompt", "messages": []});
        apply_zero_think_params(&an_cfg, &mut an_body, true, false);
        assert_eq!(an_body["thinking"]["type"], "disabled");
        assert_eq!(an_body["system"][0]["type"], "text");
        assert_eq!(an_body["system"][0]["text"], "sys prompt");
        assert_eq!(an_body["system"][0]["cache_control"]["type"], "ephemeral");

        // Anthropic skip_think_override=true preserves plain string system & omits thinking
        let mut an_skip = json!({"model": "claude-sonnet-4", "system": "sys prompt", "messages": []});
        apply_zero_think_params(&an_cfg, &mut an_skip, true, true);
        assert!(an_skip.get("thinking").is_none());
        assert_eq!(an_skip["system"], "sys prompt");

        // 2) Local endpoint (127.0.0.1 / ollama / lmstudio) -> chat_template_kwargs
        let local_cfg = DirectLlmConfig {
            base_url: "http://127.0.0.1:1234/v1".into(),
            model: "qwen3-8b".into(),
            api_key: "lm-studio".into(),
        };
        let mut local_body = json!({"model": "qwen3-8b", "messages": []});
        apply_zero_think_params(&local_cfg, &mut local_body, false, false);
        assert_eq!(local_body["chat_template_kwargs"]["enable_thinking"], false);
        assert!(local_body.get("reasoning_effort").is_none());

        // 3) DeepSeek OpenAI-compatible -> thinking.type = disabled
        let ds_cfg = DirectLlmConfig {
            base_url: "https://api.deepseek.com/v1".into(),
            model: "deepseek-reasoner".into(),
            api_key: "sk-ds".into(),
        };
        let mut ds_body = json!({"model": "deepseek-reasoner", "messages": []});
        apply_zero_think_params(&ds_cfg, &mut ds_body, false, false);
        assert_eq!(ds_body["thinking"]["type"], "disabled");
        assert!(ds_body.get("reasoning_effort").is_none());

        // 4) OpenAI / Gemini compatible -> reasoning_effort = none without conflicting keys
        let oa_cfg = DirectLlmConfig {
            base_url: "https://api.openai.com/v1".into(),
            model: "o3-mini".into(),
            api_key: "sk-oa".into(),
        };
        let mut oa_body = json!({"model": "o3-mini", "messages": []});
        apply_zero_think_params(&oa_cfg, &mut oa_body, false, false);
        assert_eq!(oa_body["reasoning_effort"], "none");
        assert!(oa_body.get("thinking").is_none());

        let gem_cfg = DirectLlmConfig {
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            model: "gemini-2.5-flash".into(),
            api_key: "sk-gem".into(),
        };
        let mut gem_body = json!({"model": "gemini-2.5-flash", "messages": []});
        apply_zero_think_params(&gem_cfg, &mut gem_body, false, false);
        assert_eq!(gem_body["reasoning_effort"], "none");
        assert!(gem_body.get("thinking").is_none());
        assert!(gem_body.get("chat_template_kwargs").is_none());
    }

    #[test]
    fn http_400_fallback_cache_tracks_endpoint_and_model_key() {
        let cfg_a = DirectLlmConfig {
            base_url: "https://compat.example.test/v1".into(),
            model: "model-alpha".into(),
            api_key: "sk-test".into(),
        };
        let cfg_b = DirectLlmConfig {
            base_url: "https://compat.example.test/v1".into(),
            model: "model-beta".into(),
            api_key: "sk-test".into(),
        };

        assert_eq!(
            think_fallback_cache_key(&cfg_a),
            "https://compat.example.test/v1/chat/completions|model-alpha"
        );
        assert!(!should_skip_think_override(&cfg_a));
        assert!(!should_skip_think_override(&cfg_b));

        assert!(mark_skip_think_override(&cfg_a));
        assert!(should_skip_think_override(&cfg_a));
        assert!(!should_skip_think_override(&cfg_b));
        assert!(!mark_skip_think_override(&cfg_a));
    }

    #[test]
    fn sse_delta_extractor_separates_thinking_from_content_for_openai_and_anthropic() {
        // OpenAI reasoning_content followed by content
        let oa_think = json!({
            "choices": [{"delta": {"reasoning_content": "先思考一下按钮位置"}}]
        });
        let (c1, t1) = extract_sse_deltas(&oa_think, false);
        assert_eq!(c1, None);
        assert_eq!(t1, Some("先思考一下按钮位置"));

        let oa_content = json!({
            "choices": [{"delta": {"content": "click @u1\n"}}]
        });
        let (c2, t2) = extract_sse_deltas(&oa_content, false);
        assert_eq!(c2, Some("click @u1\n"));
        assert_eq!(t2, None);

        // Anthropic thinking delta followed by text delta
        let an_think = json!({
            "type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "分析桌面布局"}
        });
        let (c3, t3) = extract_sse_deltas(&an_think, true);
        assert_eq!(c3, None);
        assert_eq!(t3, Some("分析桌面布局"));

        let an_text = json!({
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "done \"ok\""}
        });
        let (c4, t4) = extract_sse_deltas(&an_text, true);
        assert_eq!(c4, Some("done \"ok\""));
        assert_eq!(t4, None);
    }

    #[test]
    fn deepseek_anthropic_endpoint_converts_to_openai_chat_completions() {
        use super::{deepseek_anthropic_to_openai_endpoint, is_deepseek_anthropic_endpoint};

        assert_eq!(
            deepseek_anthropic_to_openai_endpoint("https://api.deepseek.com/anthropic").as_deref(),
            Some("https://api.deepseek.com/v1/chat/completions")
        );
        assert_eq!(
            deepseek_anthropic_to_openai_endpoint("https://api.deepseek.com/anthropic/v1/messages")
                .as_deref(),
            Some("https://api.deepseek.com/v1/chat/completions")
        );
        assert_eq!(
            deepseek_anthropic_to_openai_endpoint("https://api.anthropic.com/v1"),
            None
        );
        assert_eq!(
            deepseek_anthropic_to_openai_endpoint("https://api.deepseek.com/v1"),
            None
        );

        let ds_an = DirectLlmConfig {
            base_url: "https://api.deepseek.com/anthropic".into(),
            model: "deepseek-chat".into(),
            api_key: "sk-ds".into(),
        };
        assert!(is_deepseek_anthropic_endpoint(&ds_an));
    }
}
