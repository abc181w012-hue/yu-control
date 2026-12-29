"""DeepSeek Anthropic-compatible endpoint (/anthropic) support."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from skydive_agent.config import LLMConfig, load_config
from skydive_agent.llm.client import UnifiedDualModeLLM


def _cfg(**kw):
    return LLMConfig(
        base_url="https://api.deepseek.com/anthropic",
        model="DeepSeek-V4.1-Flash",
        dialect="deepseek",
        api_key_value="test-key",
        **kw,
    )


def test_anthropic_detection_wire_format_and_model_alias():
    llm = UnifiedDualModeLLM(_cfg())
    assert llm._is_anthropic_endpoint()
    assert llm._endpoint() == "https://api.deepseek.com/anthropic/v1/messages"
    assert llm._effective_model() == "deepseek-v4-flash"
    headers = llm._headers()
    assert headers["x-api-key"] == "test-key" and headers["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in headers

    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "hi"}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what color?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
    ]
    payload = llm.build_fast_action_payload(messages)
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["stream"] is True and payload["thinking"] == {"type": "disabled"}
    assert payload["system"] == "You are terse."
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
    image = payload["messages"][-1]["content"][1]
    assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    assert "chat_template_kwargs" not in payload and "response_format" not in payload

    reflect = llm.build_low_reflect_payload([{"role": "user", "content": "verify"}])
    assert reflect["stream"] is False and reflect["model"] == "deepseek-v4-flash"
    assert reflect["thinking"]["type"] == "enabled"
    assert reflect["thinking"]["budget_tokens"] < reflect["max_tokens"]
    assert "response_format" not in reflect

    # Explicit dialect also routes without /anthropic in URL.
    other = UnifiedDualModeLLM(LLMConfig(base_url="https://example.test/api", model="claude-x", dialect="anthropic"))
    assert other._is_anthropic_endpoint()
    assert other._endpoint() == "https://example.test/api/v1/messages"
    assert "thinking" not in other.build_fast_action_payload([{"role": "user", "content": "x"}])


def test_anthropic_fast_stream_parses_text_usage_and_ignores_thinking():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "headers": dict(request.headers), "json": json.loads(request.content)})
        sse = "\n".join(
            [
                "event: message_start",
                'data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":60}}}',
                "event: content_block_delta",
                'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hmm"}}',
                "event: content_block_delta",
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"click 10 20"}}',
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"\\ndone \\"ok\\""}}',
                "event: message_delta",
                'data: {"type":"message_delta","usage":{"output_tokens":7}}',
                "event: message_stop",
                'data: {"type":"message_stop"}',
            ]
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llm = UnifiedDualModeLLM(_cfg(), http_client=client)
            chunks = [c async for c in llm.stream_fast_action([{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}])]
            return chunks, dict(llm.last_usage), llm.last_ttft_ms

    chunks, usage, ttft = asyncio.run(run())
    assert "".join(chunks) == 'click 10 20\ndone "ok"'
    assert ttft is not None
    assert usage["prompt_tokens"] == 160 and usage["completion_tokens"] == 7
    assert usage["prompt_tokens_details"]["cached_tokens"] == 60
    assert seen[0]["url"] == "https://api.deepseek.com/anthropic/v1/messages"
    assert seen[0]["headers"]["x-api-key"] == "test-key"
    assert seen[0]["json"]["model"] == "deepseek-v4-flash"


def test_anthropic_fast_stream_error_event_raises_after_partial():
    def handler(_request: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"click 1 1"}}\n\n'
            'data: {"type":"error","error":{"message":"upstream failed"}}\n\n'
        )
        return httpx.Response(200, text=sse)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llm = UnifiedDualModeLLM(_cfg(), http_client=client)
            stream = llm.stream_fast_action([{"role": "user", "content": "x"}])
            assert await anext(stream) == "click 1 1"
            with pytest.raises(RuntimeError, match="Fast action LLM stream error"):
                await anext(stream)

    asyncio.run(run())


def test_anthropic_reflect_parses_json_and_rescues_thinking_only():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "checked screen"},
                        {
                            "type": "text",
                            "text": json.dumps({
                                "task_completed": False,
                                "should_continue": True,
                                "next_action_plan": "click Save",
                            }),
                        },
                    ],
                    "usage": {"input_tokens": 500, "output_tokens": 40, "cache_read_input_tokens": 300},
                },
            )
        assert body["thinking"] == {"type": "disabled"} and body["stream"] is False
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}],
                "usage": {"input_tokens": 600, "output_tokens": 20},
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llm = UnifiedDualModeLLM(_cfg(), http_client=client)
            res = await llm.reflect_low_thinking([{"role": "user", "content": "verify"}])
            assert '"task_completed": false' in res.content
            assert res.reasoning_content == "checked screen"
            assert res.usage["prompt_tokens"] == 800 and res.usage["prompt_tokens_details"]["cached_tokens"] == 300
            # Then force the rescue path: only thinking returned.
            calls["n"] = 0

            def thinking_only(_request: httpx.Request) -> httpx.Response:
                calls["n"] += 1
                if calls["n"] == 1:
                    return httpx.Response(
                        200,
                        json={"content": [{"type": "thinking", "thinking": "partial"}], "usage": {}},
                    )
                return httpx.Response(
                    200,
                    json={"content": [{"type": "text", "text": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}]},
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(thinking_only)) as c2:
                llm2 = UnifiedDualModeLLM(_cfg(), http_client=c2)
                res2 = await llm2.reflect_low_thinking([{"role": "user", "content": "verify"}])
                assert '"task_completed": true' in res2.content

            # Non-JSON action lines from the primary reflection must trigger a strict rescue too.
            calls["n"] = 0
            rescue_payloads = []

            def action_lines(act_request: httpx.Request) -> httpx.Response:
                calls["n"] += 1
                rescue_payloads.append(json.loads(act_request.content))
                if calls["n"] == 1:
                    return httpx.Response(200, json={"content": [{"type": "text", "text": 'click 10 20\ndone "ok"'}]})
                return httpx.Response(
                    200,
                    json={"content": [{"type": "text", "text": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}]},
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(action_lines)) as c3:
                llm3 = UnifiedDualModeLLM(_cfg(), http_client=c3)
                res3 = await llm3.reflect_low_thinking([{"role": "user", "content": "verify"}])
                assert '"task_completed": true' in res3.content
                assert len(rescue_payloads) == 2
                assert "[SLOW VERIFIER MODE]" in rescue_payloads[1]["system"]
                assert rescue_payloads[1]["stream"] is False

    asyncio.run(run())


def test_env_local_and_config_model_alias_load(tmp_path, monkeypatch):
    for k in ("SKYDIVE_API_BASE_URL", "SKYDIVE_MODEL", "SKYDIVE_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[llm]\nbase_url = "https://api.deepseek.com/anthropic"\nmodel = "DeepSeek-V4.1-Flash"\n',
        encoding="utf-8",
    )
    (tmp_path / ".env.local").write_text('SKYDIVE_API_TOKEN="dummy-key"\n', encoding="utf-8")
    cfg = load_config(cfg_file)
    llm = UnifiedDualModeLLM(cfg.llm)
    assert cfg.llm.base_url == "https://api.deepseek.com/anthropic"
    assert cfg.llm.model == "DeepSeek-V4.1-Flash"
    assert llm._endpoint().endswith("/anthropic/v1/messages")
    assert llm._effective_model() == "deepseek-v4-flash"
