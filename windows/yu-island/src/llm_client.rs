use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use futures_util::StreamExt;
use serde_json::{json, Value};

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
    let url = cfg.endpoint_url();
    let b64_img = B64.encode(jpeg_bytes);

    let req = if cfg.is_anthropic_protocol() {
        let body = json!({
            "model": cfg.model,
            "max_tokens": 512,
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
        });
        http.post(&url)
            .header("x-api-key", &cfg.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
    } else {
        let body = json!({
            "model": cfg.model,
            "max_tokens": 512,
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
        });
        http.post(&url).bearer_auth(&cfg.api_key).json(&body)
    };

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Stream vision request failed: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("LLM HTTP {status}: {err_body}"));
    }

    let mut stream = resp.bytes_stream();
    let mut sse_buf = String::new();
    let mut line_buf = String::new();
    let mut full_text = String::new();
    let is_anthropic = cfg.is_anthropic_protocol();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("SSE chunk error: {e}"))?;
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
            let delta = if is_anthropic {
                val.get("delta")
                    .and_then(|d| d.get("text"))
                    .and_then(Value::as_str)
            } else {
                val.get("choices")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
            };
            if let Some(piece) = delta {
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
    let url = cfg.endpoint_url();
    if cfg.is_anthropic_protocol() {
        let body = json!({
            "model": cfg.model,
            "max_tokens": 2048,
            "temperature": 0.2,
            "system": system_prompt,
            "messages": [{ "role": "user", "content": user_prompt }]
        });
        let resp = http
            .post(&url)
            .header("x-api-key", &cfg.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Specialist Anthropic request failed: {e}"))?;
        let val: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid Anthropic JSON: {e}"))?;
        return extract_anthropic_text(&val)
            .ok_or_else(|| format!("Unexpected Anthropic response: {val}"));
    }

    let body = json!({
        "model": cfg.model,
        "max_tokens": 2048,
        "temperature": 0.2,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ]
    });
    let resp = http
        .post(&url)
        .bearer_auth(&cfg.api_key)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Specialist OpenAI request failed: {e}"))?;
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid OpenAI JSON: {e}"))?;
    extract_openai_text(&val).ok_or_else(|| format!("Unexpected OpenAI response: {val}"))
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
        build_protocol_probe_candidates, classify_probe_response, extract_anthropic_text,
        extract_openai_text, ApiProtocolKind, DirectLlmConfig,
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
}
