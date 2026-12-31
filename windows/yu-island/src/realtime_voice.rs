#![allow(dead_code)]

use std::time::Duration;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{
        client::IntoClientRequest,
        http::{header::AUTHORIZATION, HeaderName, HeaderValue, Request},
        Message,
    },
};

/// Supported native full-duplex Realtime voice + vision providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RealtimeProviderKind {
    OpenAiRealtime,
    GeminiLive,
    QwenOmniRealtime,
    DoubaoSeedRealtime,
}

impl RealtimeProviderKind {
    /// Parses a flexible provider identifier (case/dash/underscore-insensitive).
    pub fn from_label(s: &str) -> Option<Self> {
        let norm = s.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match norm.as_str() {
            "openai"
            | "openai_realtime"
            | "openairealtime"
            | "gpt_realtime"
            | "gpt_4o_realtime" => Some(Self::OpenAiRealtime),
            "gemini"
            | "gemini_live"
            | "geminilive"
            | "google_live"
            | "bidi_generate_content" => Some(Self::GeminiLive),
            "qwen"
            | "qwen_omni"
            | "qwen_realtime"
            | "qwen_omni_realtime"
            | "qwenomnirealtime"
            | "dashscope"
            | "dashscope_realtime" => Some(Self::QwenOmniRealtime),
            "doubao"
            | "doubao_seed"
            | "doubao_realtime"
            | "doubao_seed_realtime"
            | "doubaoseedrealtime"
            | "volcengine"
            | "bytedance" => Some(Self::DoubaoSeedRealtime),
            _ => None,
        }
    }

    pub fn as_label(&self) -> &'static str {
        match self {
            Self::OpenAiRealtime => "openai_realtime",
            Self::GeminiLive => "gemini_live",
            Self::QwenOmniRealtime => "qwen_omni_realtime",
            Self::DoubaoSeedRealtime => "doubao_seed_realtime",
        }
    }

    /// Returns the provider's canonical full-duplex WebSocket endpoint URL.
    pub fn default_ws_url(&self, model: &str, api_key: &str) -> String {
        let trimmed_model = model.trim();
        let trimmed_key = api_key.trim();
        match self {
            Self::OpenAiRealtime => {
                let m = if trimmed_model.is_empty() {
                    "gpt-4o-realtime-preview"
                } else {
                    trimmed_model
                };
                format!("wss://api.openai.com/v1/realtime?model={m}")
            }
            Self::GeminiLive => {
                format!(
                    "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={trimmed_key}"
                )
            }
            Self::QwenOmniRealtime => {
                let m = if trimmed_model.is_empty() {
                    "qwen-omni-turbo-realtime"
                } else {
                    trimmed_model
                };
                format!("wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model={m}")
            }
            Self::DoubaoSeedRealtime => {
                "wss://openspeech.bytedance.com/api/v3/realtime".to_string()
            }
        }
    }
}

/// Full-duplex Realtime WebSocket session configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeSessionConfig {
    pub provider: RealtimeProviderKind,
    pub ws_url: String,
    pub api_key: String,
    pub model: String,
    pub system_prompt: String,
    pub silence_duration_ms: u32,
}

/// Normalized upstream event decoded from any of the four Realtime providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealtimeServerEvent {
    PartialTranscript(String),
    FinalTranscript(String),
    TextDelta(String),
    TurnComplete,
    Error(String),
}

/// Builds the initial session configuration JSON frame for the active provider.
pub fn build_session_setup_frame(cfg: &RealtimeSessionConfig) -> Value {
    match cfg.provider {
        RealtimeProviderKind::OpenAiRealtime | RealtimeProviderKind::QwenOmniRealtime => {
            json!({
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": cfg.system_prompt,
                    "input_audio_format": "pcm16",
                    "turn_detection": {
                        "type": "server_vad",
                        "silence_duration_ms": cfg.silence_duration_ms,
                        "prefix_padding_ms": 280,
                        "create_response": true
                    }
                }
            })
        }
        RealtimeProviderKind::GeminiLive => {
            let raw_model = cfg.model.trim();
            let model_path = if raw_model.is_empty() {
                "models/gemini-2.5-flash".to_string()
            } else if raw_model.starts_with("models/") {
                raw_model.to_string()
            } else {
                format!("models/{raw_model}")
            };
            json!({
                "setup": {
                    "model": model_path,
                    "generationConfig": {
                        "responseModalities": ["TEXT"],
                        "thinkingConfig": {
                            "thinkingBudget": 0
                        }
                    },
                    "realtimeInputConfig": {
                        "automaticActivityDetection": {
                            "silenceDurationMs": cfg.silence_duration_ms
                        }
                    },
                    "systemInstruction": {
                        "parts": [
                            {
                                "text": cfg.system_prompt
                            }
                        ]
                    }
                }
            })
        }
        RealtimeProviderKind::DoubaoSeedRealtime => {
            let model_name = if cfg.model.trim().is_empty() {
                "doubao-seed-realtime"
            } else {
                cfg.model.trim()
            };
            json!({
                "event": "StartSession",
                "model": model_name,
                "session": {
                    "modalities": ["text"],
                    "system_prompt": cfg.system_prompt,
                    "vad": {
                        "silence_duration_ms": cfg.silence_duration_ms
                    },
                    "input_audio": {
                        "format": "pcm16",
                        "codec": "pcm",
                        "sample_rate": 24000,
                        "supported_sample_rates": [24000, 16000],
                        "channels": 1,
                        "bits_per_sample": 16
                    }
                }
            })
        }
    }
}

/// Encodes a little-endian PCM16 audio chunk into the provider's streaming JSON frame.
pub fn build_audio_append_frame(
    provider: RealtimeProviderKind,
    pcm16_le: &[u8],
    sample_rate: u32,
) -> Value {
    let b64 = B64.encode(pcm16_le);
    let rate = if sample_rate == 0 { 24_000 } else { sample_rate };
    match provider {
        RealtimeProviderKind::OpenAiRealtime | RealtimeProviderKind::QwenOmniRealtime => {
            json!({
                "type": "input_audio_buffer.append",
                "audio": b64
            })
        }
        RealtimeProviderKind::GeminiLive => {
            json!({
                "realtimeInput": {
                    "mediaChunks": [
                        {
                            "mimeType": format!("audio/pcm;rate={rate}"),
                            "data": b64
                        }
                    ]
                }
            })
        }
        RealtimeProviderKind::DoubaoSeedRealtime => {
            json!({
                "event": "TaskRequest",
                "input_audio": {
                    "format": "pcm16",
                    "sample_rate": rate,
                    "channels": 1,
                    "data": b64
                }
            })
        }
    }
}

/// Pushes the latest desktop JPEG screenshot into the active Realtime multimodal context.
pub fn build_image_context_frame(provider: RealtimeProviderKind, jpeg_bytes: &[u8]) -> Value {
    let b64 = B64.encode(jpeg_bytes);
    match provider {
        RealtimeProviderKind::OpenAiRealtime => {
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": format!("data:image/jpeg;base64,{b64}")
                        }
                    ]
                }
            })
        }
        RealtimeProviderKind::GeminiLive => {
            json!({
                "realtimeInput": {
                    "mediaChunks": [
                        {
                            "mimeType": "image/jpeg",
                            "data": b64
                        }
                    ]
                }
            })
        }
        RealtimeProviderKind::QwenOmniRealtime => {
            json!({
                "type": "input_image_buffer.append",
                "image": b64
            })
        }
        RealtimeProviderKind::DoubaoSeedRealtime => {
            json!({
                "event": "ImageContext",
                "input_image": {
                    "mime_type": "image/jpeg",
                    "data": b64
                }
            })
        }
    }
}

/// Decodes a provider-native WebSocket JSON message into a normalized [`RealtimeServerEvent`].
pub fn parse_realtime_server_event(
    provider: RealtimeProviderKind,
    raw_json: &str,
) -> Option<RealtimeServerEvent> {
    let parsed: Value = serde_json::from_str(raw_json).ok()?;
    match provider {
        RealtimeProviderKind::OpenAiRealtime | RealtimeProviderKind::QwenOmniRealtime => {
            parse_openai_or_qwen_event(&parsed)
        }
        RealtimeProviderKind::GeminiLive => parse_gemini_live_event(&parsed),
        RealtimeProviderKind::DoubaoSeedRealtime => parse_doubao_seed_event(&parsed),
    }
}

fn parse_openai_or_qwen_event(v: &Value) -> Option<RealtimeServerEvent> {
    let etype = v.get("type").and_then(Value::as_str)?;
    match etype {
        "error" | "conversation.item.input_audio_transcription.failed" => {
            let msg = v
                .pointer("/error/message")
                .and_then(Value::as_str)
                .or_else(|| v.get("message").and_then(Value::as_str))
                .or_else(|| v.pointer("/error/code").and_then(Value::as_str))
                .unwrap_or("realtime_provider_error");
            Some(RealtimeServerEvent::Error(msg.to_string()))
        }
        "conversation.item.input_audio_transcription.delta" => {
            let delta = v
                .get("delta")
                .and_then(Value::as_str)
                .or_else(|| v.get("text").and_then(Value::as_str))?;
            if delta.is_empty() {
                None
            } else {
                Some(RealtimeServerEvent::PartialTranscript(delta.to_string()))
            }
        }
        "conversation.item.input_audio_transcription.text" => {
            // Qwen-Omni-Realtime emits incremental ASR text + unconfirmed stash tail
            let confirmed = v.get("text").and_then(Value::as_str).unwrap_or("");
            let stash = v.get("stash").and_then(Value::as_str).unwrap_or("");
            let combined = format!("{confirmed}{stash}");
            if combined.is_empty() {
                None
            } else {
                Some(RealtimeServerEvent::PartialTranscript(combined))
            }
        }
        "conversation.item.input_audio_transcription.completed" => {
            let transcript = v
                .get("transcript")
                .and_then(Value::as_str)
                .or_else(|| v.get("text").and_then(Value::as_str))?;
            if transcript.is_empty() {
                None
            } else {
                Some(RealtimeServerEvent::FinalTranscript(transcript.to_string()))
            }
        }
        "response.text.delta"
        | "response.output_text.delta"
        | "response.audio_transcript.delta"
        | "response.output_audio_transcript.delta" => {
            let delta = v
                .get("delta")
                .and_then(Value::as_str)
                .or_else(|| v.get("text").and_then(Value::as_str))?;
            if delta.is_empty() {
                None
            } else {
                Some(RealtimeServerEvent::TextDelta(delta.to_string()))
            }
        }
        "response.done" => {
            if v.pointer("/response/status").and_then(Value::as_str) == Some("failed") {
                let err_msg = v
                    .pointer("/response/status_details/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("response_failed");
                Some(RealtimeServerEvent::Error(err_msg.to_string()))
            } else {
                Some(RealtimeServerEvent::TurnComplete)
            }
        }
        _ => None,
    }
}

fn parse_gemini_live_event(v: &Value) -> Option<RealtimeServerEvent> {
    if let Some(err_obj) = v.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| err_obj.as_str())
            .unwrap_or("gemini_live_error");
        return Some(RealtimeServerEvent::Error(msg.to_string()));
    }

    let sc = v
        .get("serverContent")
        .or_else(|| v.get("server_content"))?;

    if let Some(it) = sc
        .get("inputTranscription")
        .or_else(|| sc.get("input_transcription"))
    {
        if let Some(text) = it.get("text").and_then(Value::as_str) {
            if !text.is_empty() {
                let finished = it
                    .get("finished")
                    .or_else(|| it.get("isFinal"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                return if finished {
                    Some(RealtimeServerEvent::FinalTranscript(text.to_string()))
                } else {
                    Some(RealtimeServerEvent::PartialTranscript(text.to_string()))
                };
            }
        }
    }

    if let Some(parts) = sc
        .get("modelTurn")
        .or_else(|| sc.get("model_turn"))
        .and_then(|mt| mt.get("parts"))
        .and_then(Value::as_array)
    {
        let mut text_buf = String::new();
        for part in parts {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            if let Some(piece) = part.get("text").and_then(Value::as_str) {
                text_buf.push_str(piece);
            }
        }
        if !text_buf.is_empty() {
            return Some(RealtimeServerEvent::TextDelta(text_buf));
        }
    }

    if let Some(ot_text) = sc
        .get("outputTranscription")
        .or_else(|| sc.get("output_transcription"))
        .and_then(|ot| ot.get("text"))
        .and_then(Value::as_str)
    {
        if !ot_text.is_empty() {
            return Some(RealtimeServerEvent::TextDelta(ot_text.to_string()));
        }
    }

    if sc
        .get("turnComplete")
        .or_else(|| sc.get("turn_complete"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Some(RealtimeServerEvent::TurnComplete);
    }

    None
}

fn extract_doubao_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = v.get(k).and_then(Value::as_str) {
            if !s.is_empty() {
                return Some(s);
            }
        }
        if let Some(s) = v
            .get("payload")
            .and_then(|p| p.get(k))
            .and_then(Value::as_str)
        {
            if !s.is_empty() {
                return Some(s);
            }
        }
        if let Some(s) = v.get("data").and_then(|d| d.get(k)).and_then(Value::as_str) {
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn parse_doubao_seed_event(v: &Value) -> Option<RealtimeServerEvent> {
    let ev = v
        .get("event")
        .or_else(|| v.get("type"))
        .or_else(|| v.get("message_type"))
        .and_then(Value::as_str)
        .unwrap_or("");

    match ev {
        "Error" | "SessionFailed" | "TaskFailed" | "error" => {
            let msg = extract_doubao_str(v, &["message", "error", "reason"])
                .or_else(|| v.pointer("/error/message").and_then(Value::as_str))
                .unwrap_or("doubao_realtime_error");
            Some(RealtimeServerEvent::Error(msg.to_string()))
        }
        "ASRResponse" | "AsrPartial" | "asr_partial" | "input_transcript.delta" => {
            let text = extract_doubao_str(v, &["text", "transcript", "delta"])?;
            let is_final = v
                .get("definite")
                .or_else(|| v.get("is_final"))
                .or_else(|| v.pointer("/payload/definite"))
                .or_else(|| v.pointer("/payload/is_final"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if is_final {
                Some(RealtimeServerEvent::FinalTranscript(text.to_string()))
            } else {
                Some(RealtimeServerEvent::PartialTranscript(text.to_string()))
            }
        }
        "ASRFinal" | "AsrCompleted" | "ASREnded" | "asr_final" | "input_transcript.completed" => {
            let text = extract_doubao_str(v, &["text", "transcript"])?;
            Some(RealtimeServerEvent::FinalTranscript(text.to_string()))
        }
        "ChatResponse"
        | "TextDelta"
        | "LLMResponse"
        | "TTSentenceStart"
        | "chat_response"
        | "response.text.delta" => {
            let text = extract_doubao_str(v, &["content", "delta", "text"])?;
            Some(RealtimeServerEvent::TextDelta(text.to_string()))
        }
        "ChatEnded"
        | "TurnComplete"
        | "ResponseDone"
        | "SessionFinished"
        | "TTSEnded"
        | "chat_ended"
        | "turn_complete" => Some(RealtimeServerEvent::TurnComplete),
        _ => None,
    }
}

/// Builds a `tokio-tungstenite` 0.26 client handshake [`Request`] with standard WebSocket headers
/// plus provider-specific `Authorization: Bearer ...` / protocol headers.
pub fn build_handshake_request(cfg: &RealtimeSessionConfig) -> Result<Request<()>, String> {
    let raw_url = cfg.ws_url.trim();
    let target_url = if raw_url.is_empty() {
        cfg.provider.default_ws_url(&cfg.model, &cfg.api_key)
    } else {
        raw_url.to_string()
    };

    let mut request = target_url
        .as_str()
        .into_client_request()
        .map_err(|e| format!("invalid realtime websocket url '{target_url}': {e}"))?;

    let key = cfg.api_key.trim();
    if !key.is_empty() {
        let bearer = HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|e| format!("invalid authorization header value: {e}"))?;
        match cfg.provider {
            RealtimeProviderKind::OpenAiRealtime => {
                request.headers_mut().insert(AUTHORIZATION, bearer);
                request.headers_mut().insert(
                    HeaderName::from_static("openai-beta"),
                    HeaderValue::from_static("realtime=v1"),
                );
            }
            RealtimeProviderKind::QwenOmniRealtime | RealtimeProviderKind::DoubaoSeedRealtime => {
                request.headers_mut().insert(AUTHORIZATION, bearer);
            }
            RealtimeProviderKind::GeminiLive => {
                if key.starts_with("AIza") || target_url.contains("key=") {
                    let goog_hdr = HeaderValue::from_str(key)
                        .map_err(|e| format!("invalid x-goog-api-key header value: {e}"))?;
                    request
                        .headers_mut()
                        .insert(HeaderName::from_static("x-goog-api-key"), goog_hdr);
                } else {
                    request.headers_mut().insert(AUTHORIZATION, bearer);
                }
            }
        }
    }

    Ok(request)
}

/// Connects to the configured Realtime WebSocket endpoint with Bearer headers, transmits
/// [`build_session_setup_frame`], and verifies handshake + initial server acknowledgement.
pub async fn probe_realtime_handshake(cfg: &RealtimeSessionConfig) -> Result<(), String> {
    let request = build_handshake_request(cfg)?;

    let (mut ws_stream, _resp) = tokio::time::timeout(Duration::from_secs(10), connect_async(request))
        .await
        .map_err(|_| "realtime websocket handshake timed out after 10s".to_string())?
        .map_err(|e| format!("realtime websocket handshake failed: {e}"))?;

    let setup_json = build_session_setup_frame(cfg).to_string();
    ws_stream
        .send(Message::Text(setup_json.into()))
        .await
        .map_err(|e| format!("failed to send realtime session setup frame: {e}"))?;

    if let Ok(first_msg) = tokio::time::timeout(Duration::from_millis(1500), ws_stream.next()).await
    {
        match first_msg {
            Some(Ok(Message::Text(raw_txt))) => {
                if let Some(RealtimeServerEvent::Error(err_msg)) =
                    parse_realtime_server_event(cfg.provider, &raw_txt)
                {
                    let _ = ws_stream.close(None).await;
                    return Err(format!("realtime server rejected setup: {err_msg}"));
                }
            }
            Some(Ok(Message::Close(reason))) => {
                return Err(format!(
                    "realtime server closed immediately after setup: {reason:?}"
                ));
            }
            Some(Err(ws_err)) => {
                return Err(format!("realtime websocket read error after setup: {ws_err}"));
            }
            None => {
                return Err("realtime server disconnected immediately after setup".to_string());
            }
            _ => {}
        }
    }

    let _ = ws_stream.close(None).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        build_audio_append_frame, build_handshake_request, build_image_context_frame,
        build_session_setup_frame, parse_realtime_server_event, probe_realtime_handshake,
        RealtimeProviderKind, RealtimeServerEvent, RealtimeSessionConfig,
    };
    use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
    use futures_util::{SinkExt, StreamExt};
    use serde_json::Value;
    use tokio::net::TcpListener;
    use tokio_tungstenite::{accept_async, tungstenite::Message};

    #[test]
    fn provider_labels_urls_and_session_setup_frames_match_all_four_vendors() {
        assert_eq!(
            RealtimeProviderKind::from_label("openai-realtime"),
            Some(RealtimeProviderKind::OpenAiRealtime)
        );
        assert_eq!(
            RealtimeProviderKind::from_label("GeminiLive"),
            Some(RealtimeProviderKind::GeminiLive)
        );
        assert_eq!(
            RealtimeProviderKind::from_label("qwen_omni_realtime"),
            Some(RealtimeProviderKind::QwenOmniRealtime)
        );
        assert_eq!(
            RealtimeProviderKind::from_label("doubao-seed"),
            Some(RealtimeProviderKind::DoubaoSeedRealtime)
        );
        assert_eq!(RealtimeProviderKind::from_label("unknown_vendor"), None);

        assert_eq!(
            RealtimeProviderKind::OpenAiRealtime.default_ws_url("gpt-4o-realtime", "sk-1"),
            "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime"
        );
        assert_eq!(
            RealtimeProviderKind::GeminiLive.default_ws_url("gemini-2.5-flash", "AIzaTest"),
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=AIzaTest"
        );
        assert_eq!(
            RealtimeProviderKind::QwenOmniRealtime.default_ws_url("qwen-omni-turbo-realtime", "sk-q"),
            "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen-omni-turbo-realtime"
        );
        assert_eq!(
            RealtimeProviderKind::DoubaoSeedRealtime.default_ws_url("doubao-seed", "tok"),
            "wss://openspeech.bytedance.com/api/v3/realtime"
        );

        // OpenAI / Qwen setup frame
        let oai_cfg = RealtimeSessionConfig {
            provider: RealtimeProviderKind::OpenAiRealtime,
            ws_url: String::new(),
            api_key: "sk-test".into(),
            model: "gpt-4o-realtime-preview".into(),
            system_prompt: "You are Yu desktop assistant.".into(),
            silence_duration_ms: 480,
        };
        let oai_setup = build_session_setup_frame(&oai_cfg);
        assert_eq!(oai_setup["type"], "session.update");
        assert_eq!(oai_setup["session"]["modalities"][0], "text");
        assert_eq!(oai_setup["session"]["input_audio_format"], "pcm16");
        assert_eq!(oai_setup["session"]["turn_detection"]["type"], "server_vad");
        assert_eq!(oai_setup["session"]["turn_detection"]["silence_duration_ms"], 480);
        assert_eq!(oai_setup["session"]["turn_detection"]["prefix_padding_ms"], 280);
        assert_eq!(oai_setup["session"]["turn_detection"]["create_response"], true);

        // Gemini Live setup frame
        let gem_cfg = RealtimeSessionConfig {
            provider: RealtimeProviderKind::GeminiLive,
            ws_url: String::new(),
            api_key: "AIzaKey".into(),
            model: "gemini-2.5-flash".into(),
            system_prompt: "Observe screen carefully.".into(),
            silence_duration_ms: 520,
        };
        let gem_setup = build_session_setup_frame(&gem_cfg);
        assert_eq!(gem_setup["setup"]["model"], "models/gemini-2.5-flash");
        assert_eq!(
            gem_setup["setup"]["generationConfig"]["responseModalities"][0],
            "TEXT"
        );
        assert_eq!(
            gem_setup["setup"]["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            0
        );
        assert_eq!(
            gem_setup["setup"]["realtimeInputConfig"]["automaticActivityDetection"]
                ["silenceDurationMs"],
            520
        );
        assert_eq!(
            gem_setup["setup"]["systemInstruction"]["parts"][0]["text"],
            "Observe screen carefully."
        );

        // Doubao Seed setup frame
        let db_cfg = RealtimeSessionConfig {
            provider: RealtimeProviderKind::DoubaoSeedRealtime,
            ws_url: String::new(),
            api_key: "db-token".into(),
            model: "doubao-seed-realtime".into(),
            system_prompt: "Desktop companion.".into(),
            silence_duration_ms: 450,
        };
        let db_setup = build_session_setup_frame(&db_cfg);
        assert_eq!(db_setup["event"], "StartSession");
        assert_eq!(db_setup["session"]["system_prompt"], "Desktop companion.");
        assert_eq!(db_setup["session"]["input_audio"]["format"], "pcm16");
    }

    #[test]
    fn audio_and_image_frames_encode_base64_cleanly_for_all_providers() {
        let raw_pcm: [u8; 4] = [0x00, 0x20, 0xFF, 0x7F];
        let expected_pcm_b64 = B64.encode(raw_pcm);

        let oai_aud = build_audio_append_frame(RealtimeProviderKind::OpenAiRealtime, &raw_pcm, 24_000);
        assert_eq!(oai_aud["type"], "input_audio_buffer.append");
        assert_eq!(oai_aud["audio"], expected_pcm_b64);

        let gem_aud = build_audio_append_frame(RealtimeProviderKind::GeminiLive, &raw_pcm, 16_000);
        assert_eq!(
            gem_aud["realtimeInput"]["mediaChunks"][0]["mimeType"],
            "audio/pcm;rate=16000"
        );
        assert_eq!(
            gem_aud["realtimeInput"]["mediaChunks"][0]["data"],
            expected_pcm_b64
        );

        let db_aud =
            build_audio_append_frame(RealtimeProviderKind::DoubaoSeedRealtime, &raw_pcm, 24_000);
        assert_eq!(db_aud["event"], "TaskRequest");
        assert_eq!(db_aud["input_audio"]["format"], "pcm16");
        assert_eq!(db_aud["input_audio"]["sample_rate"], 24_000);
        assert_eq!(db_aud["input_audio"]["data"], expected_pcm_b64);

        let fake_jpeg: [u8; 3] = [0xFF, 0xD8, 0xFF];
        let expected_jpg_b64 = B64.encode(fake_jpeg);

        let oai_img = build_image_context_frame(RealtimeProviderKind::OpenAiRealtime, &fake_jpeg);
        assert_eq!(oai_img["type"], "conversation.item.create");
        assert_eq!(
            oai_img["item"]["content"][0]["image_url"],
            format!("data:image/jpeg;base64,{expected_jpg_b64}")
        );

        let qwen_img =
            build_image_context_frame(RealtimeProviderKind::QwenOmniRealtime, &fake_jpeg);
        assert_eq!(qwen_img["type"], "input_image_buffer.append");
        assert_eq!(qwen_img["image"], expected_jpg_b64);

        let gem_img = build_image_context_frame(RealtimeProviderKind::GeminiLive, &fake_jpeg);
        assert_eq!(
            gem_img["realtimeInput"]["mediaChunks"][0]["mimeType"],
            "image/jpeg"
        );
        assert_eq!(
            gem_img["realtimeInput"]["mediaChunks"][0]["data"],
            expected_jpg_b64
        );

        let db_img =
            build_image_context_frame(RealtimeProviderKind::DoubaoSeedRealtime, &fake_jpeg);
        assert_eq!(db_img["event"], "ImageContext");
        assert_eq!(db_img["input_image"]["data"], expected_jpg_b64);
    }

    #[test]
    fn parses_openai_and_gemini_server_events_accurately() {
        // OpenAI Realtime events
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::OpenAiRealtime,
                r#"{"type":"conversation.item.input_audio_transcription.delta","delta":"打开"}"#
            ),
            Some(RealtimeServerEvent::PartialTranscript("打开".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::OpenAiRealtime,
                r#"{"type":"conversation.item.input_audio_transcription.completed","transcript":"打开设置面板"}"#
            ),
            Some(RealtimeServerEvent::FinalTranscript("打开设置面板".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::OpenAiRealtime,
                r#"{"type":"response.output_text.delta","delta":"好的，"}"#
            ),
            Some(RealtimeServerEvent::TextDelta("好的，".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::OpenAiRealtime,
                r#"{"type":"response.done","response":{"status":"completed"}}"#
            ),
            Some(RealtimeServerEvent::TurnComplete)
        );

        // Gemini Live events
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::GeminiLive,
                r#"{"serverContent":{"inputTranscription":{"text":"帮我看一下报错"}}}"#
            ),
            Some(RealtimeServerEvent::PartialTranscript("帮我看一下报错".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::GeminiLive,
                r#"{"serverContent":{"modelTurn":{"parts":[{"thought":true,"text":"thinking"},{"text":"第42行缺少分号"}]}}}"#
            ),
            Some(RealtimeServerEvent::TextDelta("第42行缺少分号".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::GeminiLive,
                r#"{"serverContent":{"turnComplete":true}}"#
            ),
            Some(RealtimeServerEvent::TurnComplete)
        );
    }

    #[test]
    fn parses_qwen_omni_and_doubao_seed_server_events_accurately() {
        // Qwen Omni incremental stash + audio transcript delta
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::QwenOmniRealtime,
                r#"{"type":"conversation.item.input_audio_transcription.text","text":"切到","stash":"浏览器"}"#
            ),
            Some(RealtimeServerEvent::PartialTranscript("切到浏览器".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::QwenOmniRealtime,
                r#"{"type":"response.audio_transcript.delta","delta":"正在切换"}"#
            ),
            Some(RealtimeServerEvent::TextDelta("正在切换".into()))
        );

        // Doubao Seed ASR partial/definite, chat delta, turn complete & error
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::DoubaoSeedRealtime,
                r#"{"event":"ASRResponse","payload":{"text":"点击右上角","definite":false}}"#
            ),
            Some(RealtimeServerEvent::PartialTranscript("点击右上角".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::DoubaoSeedRealtime,
                r#"{"event":"ASRResponse","payload":{"text":"点击右上角关闭","definite":true}}"#
            ),
            Some(RealtimeServerEvent::FinalTranscript("点击右上角关闭".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::DoubaoSeedRealtime,
                r#"{"event":"ChatResponse","payload":{"content":"收到，马上执行"}}"#
            ),
            Some(RealtimeServerEvent::TextDelta("收到，马上执行".into()))
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::DoubaoSeedRealtime,
                r#"{"event":"ChatEnded"}"#
            ),
            Some(RealtimeServerEvent::TurnComplete)
        );
        assert_eq!(
            parse_realtime_server_event(
                RealtimeProviderKind::DoubaoSeedRealtime,
                r#"{"event":"Error","message":"quota_exceeded"}"#
            ),
            Some(RealtimeServerEvent::Error("quota_exceeded".into()))
        );
    }

    #[tokio::test]
    async fn probe_realtime_handshake_injects_bearer_header_and_verifies_setup_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback ws listener");
        let addr = listener.local_addr().expect("local addr");

        let cfg = RealtimeSessionConfig {
            provider: RealtimeProviderKind::OpenAiRealtime,
            ws_url: format!("ws://{addr}/v1/realtime"),
            api_key: "sk-live-probe-key".into(),
            model: "gpt-4o-realtime-preview".into(),
            system_prompt: "Handshake test".into(),
            silence_duration_ms: 420,
        };

        let req = build_handshake_request(&cfg).expect("valid handshake request");
        assert_eq!(
            req.headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok()),
            Some("Bearer sk-live-probe-key")
        );
        assert_eq!(
            req.headers()
                .get("openai-beta")
                .and_then(|v| v.to_str().ok()),
            Some("realtime=v1")
        );

        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.expect("accept tcp");
            let mut ws = accept_async(tcp).await.expect("accept ws");
            let Some(Ok(Message::Text(first))) = ws.next().await else {
                panic!("expected setup text frame");
            };
            let parsed: Value = serde_json::from_str(&first).expect("valid json setup");
            assert_eq!(parsed["type"], "session.update");
            ws.send(Message::Text(r#"{"type":"session.updated"}"#.into()))
                .await
                .expect("send ack");
        });

        probe_realtime_handshake(&cfg)
            .await
            .expect("handshake probe succeeds");
        server.await.expect("mock server task finishes");
    }
}
