"""Unified Vision LLM client (OpenAI-compatible and Anthropic-compatible endpoints).

Supports fast chat & low-thinking modes for OpenAI `/chat/completions` servers and
Anthropic `/v1/messages` endpoints (auto-detected from `/anthropic` in base_url or
dialect `deepseek_anthropic`/`anthropic`), including DeepSeek Anthropic-compatible API.

Supports two execution modes against the SAME deployed model & shared KV-cache prefix:
1. `stream_fast_action(messages)`:
   - Disables CoT/thinking (`enable_thinking=False`) for sub-second token streaming.
   - Streams content deltas immediately so actions execute line-by-line without waiting for full generation.
2. `reflect_low_thinking(messages)`:
   - Enables thinking at `low` effort (`enable_thinking=True`, `reasoning_effort="low"`).
   - Requests JSON output (`response_format={"type": "json_object"}`) to decide whether to continue and plan the next step.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

import httpx

from ..config import LLMConfig, sanitize_api_token, sanitize_ascii_field


def _ensure_loopback_no_proxy() -> None:
    """Prevent macOS system proxies (e.g. ClashX/Surge) from intercepting local 127.0.0.1/localhost LLM tunnels."""
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


@dataclass
class LLMCallResult:
    content: str
    reasoning_content: str = ""
    elapsed_ms: float = 0.0
    ttft_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)


class DualModeLLM(Protocol):
    last_usage: dict[str, Any]
    last_ttft_ms: float | None

    def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]: ...
    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult: ...
    async def aclose(self) -> None: ...


def _resolve_system_proxy(base_url: str) -> str | None:
    """Resolve Windows/OS system proxy via urllib.request.getproxies() for non-loopback/non-CN endpoints."""
    low = (base_url or "").lower()
    direct_hosts = (
        "127.0.0.1",
        "localhost",
        "::1",
        "api.deepseek.com",
        "api.siliconflow.cn",
        "dashscope.aliyuncs.com",
        "open.bigmodel.cn",
        "ark.cn-beijing.volces.com",
    )
    if any(h in low for h in direct_hosts):
        return None
    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    try:
        import urllib.request
        proxies = (
            urllib.request.getproxies_registry()
            if hasattr(urllib.request, "getproxies_registry")
            else urllib.request.getproxies()
        )
        proxy = (proxies.get("https") or proxies.get("http") or "").strip()
        if proxy:
            if "://" not in proxy:
                proxy = f"http://{proxy}"
            return proxy
    except Exception:
        pass
    return None


class UnifiedDualModeLLM:
    def __init__(
        self,
        cfg: LLMConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        session_id: str | None = None,
    ):
        self.cfg = cfg
        self.session_id: str = session_id or f"s_{uuid.uuid4().hex[:16]}"
        _ensure_loopback_no_proxy()
        self._owns_client = http_client is None
        self._client = http_client or self._build_http_client()
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None
        self._dedup_checked: bool = False
        self._dedup_enabled: bool = False
        self._uploaded_img_keys: set[str] = set()
        self._fallback_active: bool = False

    def _build_http_client(self) -> httpx.AsyncClient:
        sys_proxy = _resolve_system_proxy(self.cfg.base_url)
        read_s = min(float(self.cfg.timeout_s), 20.0)
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(read_s, connect=4.0, write=10.0, pool=5.0),
            # Short keepalive prevents reusing NAT-dropped/half-open TLS sockets after minutes of idle
            "limits": httpx.Limits(
                max_keepalive_connections=0 if sys_proxy else 4,
                keepalive_expiry=8.0,
            ),
        }
        if sys_proxy:
            client_kwargs["proxy"] = sys_proxy
            client_kwargs["trust_env"] = False
        return httpx.AsyncClient(**client_kwargs)

    async def _reset_http_client(self) -> None:
        transport = getattr(self._client, "_transport", None)
        if transport is not None and not isinstance(transport, httpx.AsyncHTTPTransport):
            return
        old = self._client
        was_owner = self._owns_client
        self._client = self._build_http_client()
        self._owns_client = True
        if was_owner:
            try:
                await old.aclose()
            except Exception:
                pass

    def for_session(self, session_id: str) -> "UnifiedDualModeLLM":
        """Create a lightweight session-isolated client sharing the underlying HTTP pool."""
        child = UnifiedDualModeLLM(self.cfg, http_client=self._client, session_id=session_id)
        child._dedup_checked = self._dedup_checked
        child._dedup_enabled = self._dedup_enabled
        child._fallback_active = self._fallback_active
        return child

    def _can_fallback(self) -> bool:
        fb_url = (self.cfg.fallback_base_url or "").strip().rstrip("/")
        return bool(fb_url) and not self._fallback_active and fb_url != self.cfg.base_url.rstrip("/")

    def _activate_fallback(self, reason: str) -> bool:
        if not self._can_fallback():
            return False
        fb_url = self.cfg.fallback_base_url.strip().rstrip("/")
        if not fb_url.endswith("/v1"):
            fb_url = f"{fb_url}/v1"
        self.cfg.base_url = fb_url
        if self.cfg.fallback_model:
            self.cfg.model = self.cfg.fallback_model.strip()
        if self.cfg.fallback_api_key_value:
            self.cfg.api_key_value = self.cfg.fallback_api_key_value.strip()
            self.cfg.api_key_cleared = False
        self._fallback_active = True
        self._dedup_checked = True
        self._dedup_enabled = False
        self._uploaded_img_keys.clear()
        print(
            f"[LLM FALLBACK] Primary unreachable ({reason}) -> switched to {self.cfg.base_url} ({self.cfg.model})",
            flush=True,
        )
        return True

    def _base_root(self) -> str:
        b = self.cfg.base_url.rstrip("/")
        return b[:-3] if b.endswith("/v1") else b

    def _is_anthropic_endpoint(self) -> bool:
        """True for Anthropic Messages API endpoints (including DeepSeek `/anthropic`)."""
        u = (self.cfg.base_url or "").strip().lower().rstrip("/")
        d = (self.cfg.dialect or "").strip().lower()
        return d in ("anthropic", "claude", "deepseek_anthropic") or "/anthropic" in u or u.endswith("/v1/messages") or u.endswith("/messages")

    def _effective_model(self) -> str:
        model = sanitize_ascii_field(self.cfg.model)
        u = (self.cfg.base_url or "").strip().lower()
        if "deepseek" in u:
            alias = model.strip().lower().replace("_", "-").replace(" ", "-")
            if alias in {"deepseek-v4.1-flash", "deepseek-4.1-flash", "deepseek-v4-1-flash", "deepseekv4flash", "deepseek-v4flash"}:
                return "deepseek-v4-flash"
        return model

    def _anthropic_deepseek(self) -> bool:
        u = (self.cfg.base_url or "").strip().lower()
        d = (self.cfg.dialect or "").strip().lower()
        return "deepseek" in u or d in ("deepseek", "deepseek_anthropic")

    @staticmethod
    def _anthropic_content_parts(content: Any) -> list[dict[str, Any]]:
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content.strip() else []
        parts: list[dict[str, Any]] = []
        if not isinstance(content, list):
            return parts
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append({"type": "text", "text": item})
                continue
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append({"type": "text", "text": text})
            elif kind == "image_url":
                iu = item.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else iu
                if not isinstance(url, str):
                    continue
                if url.startswith("data:"):
                    header, sep, data = url[5:].partition(",")
                    if not sep or not data:
                        continue
                    meta = header.split(";", 1)[0].strip() or "image/jpeg"
                    if "base64" in header.lower():
                        parts.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": meta, "data": data},
                        })
                elif url.startswith(("http://", "https://")):
                    parts.append({"type": "image", "source": {"type": "url", "url": url}})
            elif kind == "image" and isinstance(item.get("source"), dict):
                parts.append(item)
        return parts

    def _anthropic_wire(self, messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        wire: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").strip().lower()
            content = msg.get("content", "")
            if role == "system":
                if isinstance(content, str):
                    if content.strip():
                        system_parts.append(content)
                elif isinstance(content, list):
                    for part in self._anthropic_content_parts(content):
                        if part.get("type") == "text" and part.get("text"):
                            system_parts.append(str(part["text"]))
                continue
            wire_role = "assistant" if role == "assistant" else "user"
            parts = self._anthropic_content_parts(content)
            if not parts:
                continue
            if wire and wire[-1]["role"] == wire_role:
                wire[-1]["content"].extend(parts)
            else:
                wire.append({"role": wire_role, "content": parts})
        if not wire:
            wire = [{"role": "user", "content": [{"type": "text", "text": "(empty)"}]}]
        if wire[0]["role"] != "user":
            wire.insert(0, {"role": "user", "content": [{"type": "text", "text": "(context)"}]})
        return "\n\n".join(system_parts), wire

    @staticmethod
    def _looks_like_json_object(raw: str) -> bool:
        text = (raw or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return False
        try:
            return isinstance(json.loads(text[start : end + 1]), dict)
        except Exception:
            return False

    @staticmethod
    def _anthropic_usage(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        def as_int(v: Any) -> int:
            return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0
        inp = as_int(raw.get("input_tokens"))
        out = as_int(raw.get("output_tokens"))
        cache_read = as_int(raw.get("cache_read_input_tokens"))
        cache_create = as_int(raw.get("cache_creation_input_tokens"))
        prompt = inp + cache_read + cache_create
        return {
            "prompt_tokens": prompt,
            "completion_tokens": out,
            "total_tokens": prompt + out,
            "prompt_tokens_details": {"cached_tokens": cache_read},
            "cache_creation_input_tokens": cache_create,
            "cache_read_input_tokens": cache_read,
        }

    @staticmethod
    def _apply_anthropic_cache_control(
        system: str,
        wire: list[dict[str, Any]],
    ) -> tuple[str | list[dict[str, Any]], list[dict[str, Any]]]:
        """Attach ephemeral cache_control breakpoints to large system prompts (>=1000 chars) & multi-turn prefix."""
        sys_out: str | list[dict[str, Any]] = system
        if system and len(system) >= 1000:
            sys_out = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        if len(wire) >= 3:
            prev_content = wire[-2].get("content")
            if isinstance(prev_content, list) and prev_content:
                for block in reversed(prev_content):
                    if isinstance(block, dict) and block.get("type") == "text":
                        block["cache_control"] = {"type": "ephemeral"}
                        break
        return sys_out, wire

    def _build_anthropic_fast_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        system, wire = self._anthropic_wire(messages)
        sys_field, wire = self._apply_anthropic_cache_control(system, wire)
        payload: dict[str, Any] = {
            "model": self._effective_model(),
            "max_tokens": self.cfg.action_max_tokens,
            "temperature": 0.1,
            "stream": True,
            "messages": wire,
        }
        if sys_field:
            payload["system"] = sys_field
        if self._anthropic_deepseek():
            payload["thinking"] = {"type": "disabled"}
        return payload

    def _build_anthropic_reflect_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        system, wire = self._anthropic_wire(messages)
        sys_field, wire = self._apply_anthropic_cache_control(system, wire)
        payload: dict[str, Any] = {
            "model": self._effective_model(),
            "max_tokens": self.cfg.reflect_max_tokens,
            "temperature": 0.2,
            "stream": False,
            "messages": wire,
        }
        if sys_field:
            payload["system"] = sys_field
        if self._anthropic_deepseek():
            effort = (self.cfg.reflect_reasoning_effort or "low").strip().lower()
            if effort in ("none", "off", "disabled", "0"):
                payload["thinking"] = {"type": "disabled"}
            else:
                cap = 256 if effort in ("minimal", "min") else 1024
                budget = min(cap, max(128, int(self.cfg.reflect_max_tokens) // 8))
                if budget < int(self.cfg.reflect_max_tokens):
                    payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return payload

    async def _ensure_dedup_probe(self) -> bool:
        base_low = (self.cfg.base_url or "").lower()
        is_local = "127.0.0.1" in base_low or "localhost" in base_low or "::1" in base_low
        if self._is_anthropic_endpoint() or not is_local:
            self._dedup_checked = True
            self._dedup_enabled = False
            return False
        if self._dedup_checked:
            return self._dedup_enabled
        self._dedup_checked = True
        try:
            resp = await self._client.get(f"{self._base_root()}/_dedup_health", timeout=1.5)
            if resp.status_code == 200 and resp.json().get("image_dedup") is True:
                self._dedup_enabled = True
                print(f"[LLM] Image-dedup proxy detected at {self._base_root()} (1x upload per frame)", flush=True)
        except Exception:
            self._dedup_enabled = False
        return self._dedup_enabled

    def _compress_images(self, messages: list[dict[str, Any]], *, force_upload_keys: set[str] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        """Replace previously uploaded base64 screenshots with `cache://<sha256>` references."""
        if self._is_anthropic_endpoint() or not self._dedup_enabled:
            return messages, []
        force = force_upload_keys or set()
        newly_sent: list[str] = []
        out_msgs: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                out_msgs.append(msg)
                continue
            new_parts: list[Any] = []
            changed = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else None
                    if isinstance(url, str) and url.startswith("data:image/"):
                        key = hashlib.sha256(url.encode("ascii")).hexdigest()[:24]
                        changed = True
                        if key in self._uploaded_img_keys and key not in force:
                            new_parts.append({"type": "image_url", "image_url": {"url": f"cache://{key}"}})
                        else:
                            new_parts.append({"type": "image_url", "image_url": {"url": url, "cache_key": key}})
                            newly_sent.append(key)
                        continue
                new_parts.append(part)
            out_msgs.append({**msg, "content": new_parts} if changed else msg)
        return out_msgs, newly_sent

    def _is_opencode_endpoint(self) -> bool:
        u = (self.cfg.base_url or "").strip().lower()
        key = sanitize_api_token(self.cfg.api_key())
        return ("opencode.ai" in u) or key.startswith("oc_sk_")

    def _headers(self) -> dict[str, str]:
        safe_sid = sanitize_ascii_field(self.session_id) or "default"
        headers = {
            "Content-Type": "application/json",
            "X-SkyDive-Session-Id": safe_sid,
        }
        if self._is_anthropic_endpoint():
            headers["anthropic-version"] = "2023-06-01"
            if key := sanitize_api_token(self.cfg.api_key()):
                headers["x-api-key"] = key
            return headers
        if key := sanitize_api_token(self.cfg.api_key()):
            headers["Authorization"] = f"Bearer {key}"
        if self._is_opencode_endpoint():
            headers["x-opencode-session"] = safe_sid if safe_sid.startswith("ses_") else f"ses_{safe_sid}"
        return headers

    def _endpoint(self) -> str:
        base = sanitize_ascii_field(self.cfg.base_url).rstrip("/")
        if self._is_anthropic_endpoint():
            if base.endswith("/messages"):
                return base
            if base.endswith("/v1"):
                return f"{base}/messages"
            return f"{base}/v1/messages"
        return f"{base}/chat/completions"

    def _supports_template_kwargs(self) -> bool:
        d = (self.cfg.dialect or "").strip().lower()
        u = (self.cfg.base_url or "").strip().lower()
        if d in ("openai", "gemini", "openai_realtime", "gemini_live"):
            return False
        if "api.openai.com" in u or "generativelanguage.googleapis.com" in u or self._is_opencode_endpoint():
            return False
        return True

    def build_fast_action_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if self._is_anthropic_endpoint():
            return self._build_anthropic_fast_payload(messages)
        payload: dict[str, Any] = {
            "model": self._effective_model(),
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.cfg.action_max_tokens,
            "temperature": 0.1,
        }
        if self._supports_template_kwargs():
            template_kwargs: dict[str, Any] = {"enable_thinking": False}
            if self.cfg.dialect.lower() == "deepseek":
                template_kwargs["thinking_mode"] = "chat"
            payload["chat_template_kwargs"] = template_kwargs
        return payload

    def build_low_reflect_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if self._is_anthropic_endpoint():
            return self._build_anthropic_reflect_payload(messages)
        payload: dict[str, Any] = {
            "model": self._effective_model(),
            "messages": messages,
            "stream": False,
            "temperature": 0.2,
            "max_tokens": self.cfg.reflect_max_tokens,
        }
        base_low = (self.cfg.base_url or "").lower()
        is_local_lmstudio = (":1234" in base_low) or (
            self.cfg.dialect.lower() == "openai"
            and ("127.0.0.1" in base_low or "localhost" in base_low)
        )
        if not is_local_lmstudio:
            payload["response_format"] = {"type": "json_object"}
        if self._supports_template_kwargs():
            effort = (self.cfg.reflect_reasoning_effort or "low").strip().lower()
            if effort in ("none", "off", "disabled", "0"):
                template_kwargs: dict[str, Any] = {"enable_thinking": False}
                if self.cfg.dialect.lower() == "deepseek":
                    template_kwargs["thinking_mode"] = "chat"
            else:
                template_kwargs = {
                    "enable_thinking": True,
                    "reasoning_effort": self.cfg.reflect_reasoning_effort,
                }
                if self.cfg.dialect.lower() == "deepseek":
                    template_kwargs["thinking_mode"] = "thinking"
                else:
                    payload["reasoning_effort"] = self.cfg.reflect_reasoning_effort
            payload["chat_template_kwargs"] = template_kwargs
        return payload

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        if self._is_anthropic_endpoint():
            async for delta in self._stream_fast_action_anthropic(messages):
                yield delta
            return
        await self._ensure_dedup_probe()
        self.last_usage = {}
        self.last_ttft_ms = None
        t0 = time.perf_counter()

        force_keys: set[str] | None = None
        for attempt in range(5):
            wire_msgs, newly_sent = self._compress_images(messages, force_upload_keys=force_keys)
            payload = self.build_fast_action_payload(wire_msgs)
            yielded_any = False
            try:
                async with self._client.stream("POST", self._endpoint(), headers=self._headers(), json=payload) as resp:
                    if resp.status_code == 409 and attempt == 0:
                        raw_err = await resp.aread()
                        try:
                            missing = set(json.loads(raw_err).get("missing_keys") or [])
                        except Exception:
                            missing = set(self._uploaded_img_keys)
                        self._uploaded_img_keys.difference_update(missing)
                        force_keys = missing or set(self._uploaded_img_keys)
                        continue
                    if resp.status_code in (429, 502, 503, 504):
                        if self._activate_fallback(f"HTTP {resp.status_code}"):
                            force_keys = None
                            continue
                        # Auto-downgrade Gemini 3.5/3.6/3.7/3.8 Flash on 503 high-demand spike to flash-lite
                        if (
                            resp.status_code in (429, 503)
                            and "generativelanguage.googleapis.com" in self.cfg.base_url.lower()
                            and self.cfg.model.lower().startswith("gemini-")
                            and not self.cfg.model.lower().endswith("-lite")
                        ):
                            print(
                                f"[LLM RETRY] {self.cfg.model} HTTP {resp.status_code} -> switching to gemini-3.5-flash-lite",
                                flush=True,
                            )
                            self.cfg.model = "gemini-3.5-flash-lite"
                            force_keys = None
                            await asyncio.sleep(0.4)
                            continue
                        if attempt < 2:
                            await asyncio.sleep(0.6 * (attempt + 1))
                            continue
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                        raise RuntimeError(f"Fast action LLM HTTP {resp.status_code}: {body}")
                    self._uploaded_img_keys.update(newly_sent)
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if ev.get("error") is not None:
                            # Normal stream completion would flush a potentially truncated action.
                            raise RuntimeError("Fast action LLM stream error")
                        if isinstance(ev.get("usage"), dict):
                            self.last_usage = ev["usage"]
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            if self.last_ttft_ms is None:
                                self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                            yielded_any = True
                            yield content
                    break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                if not yielded_any:
                    if self._activate_fallback(type(exc).__name__):
                        await self._reset_http_client()
                        force_keys = None
                        continue
                    if attempt < 4:
                        print(f"[LLM RETRY] {type(exc).__name__} on attempt {attempt + 1}, rebuilding pool...", flush=True)
                        await self._reset_http_client()
                        await asyncio.sleep(0.05)
                        continue
                raise

    async def _stream_fast_action_anthropic(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.last_usage = {}
        self.last_ttft_ms = None
        t0 = time.perf_counter()
        for attempt in range(3):
            payload = self.build_fast_action_payload(messages)
            yielded_any = False
            try:
                async with self._client.stream("POST", self._endpoint(), headers=self._headers(), json=payload) as resp:
                    if resp.status_code in (500, 502, 503, 504):
                        if self._activate_fallback(f"HTTP {resp.status_code}"):
                            continue
                        if (
                            resp.status_code == 500
                            and self._anthropic_deepseek()
                            and self._effective_model() == "deepseek-flash"
                        ):
                            print("[LLM FALLBACK] deepseek-flash returned HTTP 500, retrying with deepseek-chat", flush=True)
                            self.cfg.model = "deepseek-chat"
                            await asyncio.sleep(0.15)
                            continue
                        if attempt < 2:
                            await asyncio.sleep(0.2 * (attempt + 1))
                            continue
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                        raise RuntimeError(f"Fast action LLM HTTP {resp.status_code}: {body}")
                    raw_usage: dict[str, Any] = {}
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        etype = ev.get("type")
                        if etype == "error":
                            raise RuntimeError("Fast action LLM stream error")
                        if etype == "message_start":
                            msg = ev.get("message") or {}
                            if isinstance(msg.get("usage"), dict):
                                raw_usage.update(msg["usage"])
                                self.last_usage = self._anthropic_usage(raw_usage)
                        elif etype == "message_delta":
                            if isinstance(ev.get("usage"), dict):
                                raw_usage.update(ev["usage"])
                                self.last_usage = self._anthropic_usage(raw_usage)
                        elif etype == "content_block_delta":
                            delta = ev.get("delta") or {}
                            if delta.get("type") == "text_delta":
                                content = delta.get("text") or ""
                                if content:
                                    if self.last_ttft_ms is None:
                                        self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                                    yielded_any = True
                                    yield content
                        elif etype == "message_stop":
                            break
                    if raw_usage:
                        self.last_usage = self._anthropic_usage(raw_usage)
                    break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                if not yielded_any:
                    if self._activate_fallback(type(exc).__name__):
                        await self._reset_http_client()
                        continue
                    if attempt < 2:
                        print(f"[LLM RETRY] anthropic {type(exc).__name__} on attempt {attempt + 1}, rebuilding pool...", flush=True)
                        await self._reset_http_client()
                        await asyncio.sleep(0.1)
                        continue
                raise

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        if self._is_anthropic_endpoint():
            return await self._reflect_low_thinking_anthropic(messages)
        await self._ensure_dedup_probe()
        t0 = time.perf_counter()
        force_keys: set[str] | None = None
        resp: httpx.Response | None = None
        for attempt in range(5):
            wire_msgs, newly_sent = self._compress_images(messages, force_upload_keys=force_keys)
            payload = self.build_low_reflect_payload(wire_msgs)
            try:
                resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                if self._activate_fallback(type(exc).__name__):
                    await self._reset_http_client()
                    force_keys = None
                    continue
                if attempt < 4:
                    print(f"[REFLECT RETRY] {type(exc).__name__} on attempt {attempt + 1}, rebuilding pool...", flush=True)
                    await self._reset_http_client()
                    await asyncio.sleep(0.05)
                    continue
                raise
            if resp.status_code == 409 and attempt == 0:
                try:
                    missing = set(resp.json().get("missing_keys") or [])
                except Exception:
                    missing = set(self._uploaded_img_keys)
                self._uploaded_img_keys.difference_update(missing)
                force_keys = missing or set(self._uploaded_img_keys)
                continue
            if resp.status_code in (429, 502, 503, 504):
                if self._activate_fallback(f"HTTP {resp.status_code}"):
                    force_keys = None
                    continue
                if (
                    resp.status_code in (429, 503)
                    and "generativelanguage.googleapis.com" in self.cfg.base_url.lower()
                    and self.cfg.model.lower().startswith("gemini-")
                    and not self.cfg.model.lower().endswith("-lite")
                ):
                    self.cfg.model = "gemini-3.5-flash-lite"
                    force_keys = None
                    await asyncio.sleep(0.3)
                    continue
                if attempt < 3:
                    await asyncio.sleep(0.3 * (attempt + 1))
                    continue
            if resp.status_code < 400:
                self._uploaded_img_keys.update(newly_sent)
            break
        assert resp is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"Reflection LLM HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        self.last_usage = usage
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices else {}
        content = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip() if isinstance(msg, dict) else ""
        if not content:
            # Reasoning hit reflect_max_tokens inside <think>; rescue strict JSON immediately with thinking disabled.
            rescue_msgs = list(wire_msgs) + [
                {
                    "role": "user",
                    "content": (
                        f"[Completed reasoning excerpt]\n{reasoning[-2000:]}\n\n"
                        "Output ONLY the final valid JSON object with exact keys: "
                        "task_completed, should_continue, next_action_plan."
                    ),
                }
            ]
            rescue_payload = self.build_fast_action_payload(rescue_msgs)
            rescue_payload["stream"] = False
            rescue_payload.pop("stream_options", None)
            rescue_payload["max_tokens"] = 512
            rescue_payload["response_format"] = {"type": "json_object"}
            r2 = await self._client.post(self._endpoint(), headers=self._headers(), json=rescue_payload)
            if r2.status_code < 400:
                c2 = r2.json().get("choices") or []
                m2 = c2[0].get("message") if c2 else {}
                content = (m2.get("content") or "").strip() if isinstance(m2, dict) else ""
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMCallResult(
            content=content,
            reasoning_content=reasoning,
            elapsed_ms=elapsed_ms,
            usage=usage,
        )

    async def _reflect_low_thinking_anthropic(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        t0 = time.perf_counter()
        resp: httpx.Response | None = None
        for attempt in range(3):
            payload = self.build_low_reflect_payload(messages)
            try:
                resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                if self._activate_fallback(type(exc).__name__):
                    continue
                raise
            if resp.status_code in (502, 503, 504) and self._activate_fallback(f"HTTP {resp.status_code}"):
                continue
            break
        if resp is None:
            raise RuntimeError("Reflection LLM request failed")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"Reflection LLM HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        blocks = data.get("content") if isinstance(data.get("content"), list) else []
        texts = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        thinking = "\n".join(
            str(b.get("thinking") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"
        ).strip()
        content = "\n".join(t for t in texts if t).strip()
        usage = self._anthropic_usage(data.get("usage"))
        if not self._looks_like_json_object(content):
            previous = content[-800:] if content else thinking[-2000:]
            rescue_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "[VERIFICATION OUTPUT REQUIRED]\n"
                        "Return ONLY one strict JSON object, with no action command lines and no prose, using exact keys: "
                        '{"task_completed": boolean, "should_continue": boolean, "next_action_plan": string}.\n'
                        f"Previous reasoning/response excerpt:\n{previous}"
                    ),
                }
            ]
            rescue_payload = self._build_anthropic_fast_payload(rescue_messages)
            raw_sys = rescue_payload.get("system")
            if isinstance(raw_sys, list):
                base_system = "\n".join(str(b.get("text") or "") for b in raw_sys if isinstance(b, dict))
            else:
                base_system = str(raw_sys or "")
            rescue_payload["system"] = (
                base_system
                + "\n\n[SLOW VERIFIER MODE] You are only verifying whether the task is complete. "
                "Never output click/type/press/drag/open_app or other action commands. "
                "Reply with a single JSON object containing task_completed, should_continue, next_action_plan."
            ).strip()
            rescue_payload["stream"] = False
            rescue_payload["max_tokens"] = 1024
            rescue_payload.pop("stream_options", None)
            r2 = await self._client.post(self._endpoint(), headers=self._headers(), json=rescue_payload)
            if r2.status_code < 400:
                d2 = r2.json()
                b2 = d2.get("content") if isinstance(d2.get("content"), list) else []
                c2 = "\n".join(
                    str(b.get("text") or "") for b in b2 if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
                if c2:
                    content = c2
                usage2 = self._anthropic_usage(d2.get("usage"))
                if usage2:
                    usage = usage2
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_usage = usage
        return LLMCallResult(
            content=content,
            reasoning_content=thinking,
            elapsed_ms=elapsed_ms,
            usage=usage,
        )

    async def quick_text_gate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 4,
        timeout_s: float = 2.5,
    ) -> str | None:
        """Fast text-only binary gate (no images, no thinking) for idle open-mic filtering."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            if self._is_anthropic_endpoint():
                payload = self._build_anthropic_fast_payload(messages)
                payload["stream"] = False
                payload["max_tokens"] = max(2, int(max_tokens))
                payload.pop("stream_options", None)
                resp = await self._client.post(
                    self._endpoint(),
                    headers=self._headers(),
                    json=payload,
                    timeout=timeout_s,
                )
                if resp.status_code >= 400:
                    return None
                data = resp.json()
                blocks = data.get("content") if isinstance(data.get("content"), list) else []
                text = "".join(
                    str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
                return text or None

            payload = self.build_fast_action_payload(messages)
            payload["stream"] = False
            payload["max_tokens"] = max(2, int(max_tokens))
            payload.pop("stream_options", None)
            resp = await self._client.post(
                self._endpoint(),
                headers=self._headers(),
                json=payload,
                timeout=timeout_s,
            )
            if resp.status_code >= 400:
                return None
            data = resp.json()
            choices = data.get("choices") if isinstance(data.get("choices"), list) else []
            if not choices:
                return None
            msg = choices[0].get("message") if isinstance(choices[0], dict) else {}
            text = str((msg or {}).get("content") or "").strip()
            return text or None
        except Exception:
            return None

    async def quick_vision_refine(
        self,
        prompt: str,
        frame: Any,
        *,
        max_tokens: int = 32,
        timeout_s: float = 0.9,
    ) -> str | None:
        """Single-image zero-history non-thinking refinement call (used for pre-click 2x Second Look)."""
        if frame is None or not hasattr(frame, "data_url"):
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "You refine a mouse click point on a 2x zoomed screenshot crop. "
                    "Reply ONLY with 'KEEP' or two integers 'X Y' in crop pixel coordinates. No prose."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": frame.data_url()}},
                ],
            },
        ]
        try:
            if self._is_anthropic_endpoint():
                payload = self._build_anthropic_fast_payload(messages)
                payload["stream"] = False
                payload["max_tokens"] = max(8, int(max_tokens))
                payload.pop("stream_options", None)
                resp = await self._client.post(
                    self._endpoint(),
                    headers=self._headers(),
                    json=payload,
                    timeout=timeout_s,
                )
                if resp.status_code >= 400:
                    return None
                data = resp.json()
                blocks = data.get("content") if isinstance(data.get("content"), list) else []
                text = "".join(
                    str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
                return text or None

            payload = self.build_fast_action_payload(messages)
            payload["stream"] = False
            payload["max_tokens"] = max(8, int(max_tokens))
            payload.pop("stream_options", None)
            resp = await self._client.post(
                self._endpoint(),
                headers=self._headers(),
                json=payload,
                timeout=timeout_s,
            )
            if resp.status_code >= 400:
                return None
            data = resp.json()
            choices = data.get("choices") if isinstance(data.get("choices"), list) else []
            if not choices:
                return None
            msg = choices[0].get("message") if isinstance(choices[0], dict) else {}
            text = str((msg or {}).get("content") or "").strip()
            return text or None
        except Exception:
            return None

    @property
    def supports_prefill_cache(self) -> bool:
        """Anthropic endpoints warm prompt cache automatically via cache_control breakpoints; skip dummy [PREFILL]."""
        return not self._is_anthropic_endpoint()

    async def prefill_cache(self, messages: list[dict[str, Any]]) -> float:
        """Warm-up prefill request (max_tokens=1) to populate GPU KV cache after a window rollover.

        For dual-template endpoints where `chat` and `thinking` templates use distinct prefix headers,
        warms BOTH the fast (`chat`) and slow (`thinking/low`) prefix trees so the next fast AND
        slow calls both hit 100% of the rolled-over KV cache immediately.
        """
        import asyncio

        if self._is_anthropic_endpoint():
            return 0.0
        await self._ensure_dedup_probe()
        req_msgs = list(messages)
        if not req_msgs or req_msgs[-1].get("role") != "user":
            req_msgs.append({"role": "user", "content": "[PREFILL]"})
        req_msgs, newly_sent = self._compress_images(req_msgs)

        async def _send(payload: dict[str, Any]) -> None:
            resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Prefill HTTP {resp.status_code}: {resp.text[:200]}")

        fast_payload = self.build_fast_action_payload(req_msgs)
        fast_payload["stream"] = False
        fast_payload.pop("stream_options", None)
        fast_payload["max_tokens"] = 1

        t0 = time.perf_counter()
        if self.cfg.dialect.lower() == "deepseek":
            slow_payload = self.build_low_reflect_payload(req_msgs)
            slow_payload.pop("response_format", None)
            slow_payload["max_tokens"] = 1
            await asyncio.gather(_send(fast_payload), _send(slow_payload))
        else:
            await _send(fast_payload)
        self._uploaded_img_keys.update(newly_sent)
        return (time.perf_counter() - t0) * 1000.0

    async def detect_max_model_len(self) -> int | None:
        """Query OpenAI-compatible `/v1/models` to read deployed server `max_model_len` (best-effort)."""
        if self._is_anthropic_endpoint():
            return None
        try:
            url = f"{self.cfg.base_url.rstrip('/')}/models"
            resp = await self._client.get(url, headers=self._headers(), timeout=3.0)
            if resp.status_code >= 400:
                return None
            items = resp.json().get("data") or []
            for item in items:
                if isinstance(item, dict) and item.get("id") == self.cfg.model:
                    val = item.get("max_model_len")
                    if isinstance(val, int) and val > 0:
                        return val
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("max_model_len"), int):
                    return int(item["max_model_len"])
        except Exception:
            return None
        return None

    async def release_remote_session(self) -> None:
        """Best-effort cleanup of this session's image-dedup bucket on the remote proxy."""
        if not self._dedup_enabled or not self._uploaded_img_keys:
            return
        try:
            await self._client.delete(
                f"{self._base_root()}/_dedup_session/{self.session_id}",
                headers=self._headers(),
                timeout=2.0,
            )
        except Exception:
            pass
        finally:
            self._uploaded_img_keys.clear()

    async def aclose(self) -> None:
        await self.release_remote_session()
        if self._owns_client:
            await self._client.aclose()
