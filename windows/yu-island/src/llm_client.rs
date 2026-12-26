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

#[cfg(test)]
mod tests {
    use super::{extract_anthropic_text, extract_openai_text, DirectLlmConfig};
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
}
