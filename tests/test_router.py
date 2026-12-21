import json

import httpx
import pytest

from core.llm_router import Router
from core.quality_gate import read_archive
from core.quality_gate.authoring import generate_script


@pytest.fixture
def routing(settings, monkeypatch):
    config = settings.models
    config.backoff_s = 0
    for provider in config.providers.values():
        prefix = provider.key_env.removesuffix("_API_KEY")
        monkeypatch.setenv(provider.key_env, "mock-secret")
        monkeypatch.delenv(prefix + "_BASE_URL", raising=False)
        monkeypatch.delenv(prefix + "_MODEL", raising=False)
    return config


def test_retry_and_fallback_by_task(routing):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        msg = json.loads(request.content)
        if "googleapis" in request.url.host:
            assert request.headers["x-goog-api-key"] == "mock-secret"
            assert request.url.path.endswith(":generateContent")
            assert msg["contents"][0]["parts"][0]["text"] == "输入"
            return httpx.Response(429)
        assert msg["model"] == "gpt-6.3-astra"
        assert request.headers["authorization"] == "Bearer mock-secret"
        return httpx.Response(200, json={"choices": [{"message": {"content": "稿件"}}]})

    router = Router(routing, transport=httpx.MockTransport(handler))
    assert router.complete("script", "输入") == "稿件"
    assert hosts == ["generativelanguage.googleapis.com"] * 3 + ["api.openai.com"]


def test_dsf_fail_fast_on_unauthorized(routing):
    calls = []

    def handler(req):
        calls.append(req.url.host)
        if req.url.host == "api.deepseek.com":
            return httpx.Response(401)
        assert json.loads(req.content)["model"].startswith("MiniMax")
        return httpx.Response(200, json={"choices": [{"message": {"content": "事实包"}}]})

    assert (
        Router(routing, transport=httpx.MockTransport(handler)).complete("fact_pack", "批量")
        == "事实包"
    )
    assert calls == ["api.deepseek.com", "api.minimax.io"]


def test_gemini_join_and_omit_thoughts(routing, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")

    def handler(req):
        parts = [{"text": "隐", "thought": True}, {"text": "一"}, {"text": "二"}]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})

    router = Router(routing, transport=httpx.MockTransport(handler))
    assert router.complete("final_review", "输入") == "一二"


def test_malformed_timeout_and_redaction(routing):
    def handler(req):
        if req.url.host == "api.openai.com":
            raise httpx.ReadTimeout("mock-secret")
        return httpx.Response(200, json={"candidates": []})

    router = Router(routing, transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError) as err:
        router.complete("script", "原始内容")
    assert "mock-secret" not in str(err.value) and "原始内容" not in str(err.value)
    with pytest.raises(ValueError):
        router.complete("unknown", "输入")


def test_missing_keys_no_outbound(routing, monkeypatch):
    for provider in routing.providers.values():
        monkeypatch.delenv(provider.key_env)
    router = Router(
        routing, transport=httpx.MockTransport(lambda req: pytest.fail("unexpected request"))
    )
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        router.complete("script", "输入")


def test_independent_review_then_rewrite(workspace, settings, script):
    calls = []

    class Fake:
        def complete(self, task, prompt):
            calls.append(task)
            request = json.loads(prompt)
            assert request["context"]["persona"]["persona_id"] == "c3_a"
            assert request["context"]["facts"]["subject"].startswith("Canon")
            if task == "script":
                if len(calls) > 1:
                    assert request["rejection_reasons"] == ["需复核光圈"]
                return json.dumps({"segments": [s.model_dump() for s in script.segments]})
            if len(calls) == 2:
                return '{"passed":false,"issues":["需复核光圈"]}'
            return '```json\n{"passed":true,"issues":[]}\n```'

    result = generate_script(
        workspace, settings, Fake(), script_id="new", topic_id=script.topic_id, platform="douyin"
    )
    assert calls == ["script", "final_review"] * 2
    assert read_archive(workspace)[0].script_id == result.script_id


def test_bad_generations_never_archived(workspace, settings, script):
    class Bad:
        def complete(self, task, prompt):
            return "malformed"

    with pytest.raises(ValueError, match="未产出"):
        generate_script(
            workspace, settings, Bad(), script_id="bad", topic_id=script.topic_id, platform="douyin"
        )
    assert read_archive(workspace) == []


def test_no_token_spent_on_invalid_script_id(workspace, settings, script):
    class Unused:
        def complete(self, task, prompt):
            pytest.fail("invalid script id must be rejected before API calls")

    with pytest.raises(ValueError):
        generate_script(
            workspace,
            settings,
            Unused(),
            script_id="../bad",
            topic_id=script.topic_id,
            platform="bilibili",
        )
