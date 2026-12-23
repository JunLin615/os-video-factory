import json

import httpx
import pytest

from core.llm_router import Router
from core.quality_gate import read_archive
from core.quality_gate.authoring import _storyboard, generate_script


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


@pytest.fixture
def plan(script):
    return [
        {
            **shot.model_dump(),
            "visual_type": "hyperframes_motion",
            "headline": "入瞳和螺纹" if i == 0 else "算算入瞳",
            "motion": "spec_comparison",
            "metrics": [{"label": "标称焦距", "value": 85, "unit": "mm"}],
        }
        for i, shot in enumerate(script.segments)
    ]


def test_independent_review_then_rewrite(workspace, settings, script, plan):
    calls = []
    polished = "".join(s.narration for s in script.segments)
    persona = settings.personas["c3_a"]
    persona.tts.voice = "private-voice-id"
    triggers = ["文案", "口播稿", "抖音脚本", "分镜", "前3秒钩子", "爆款"]

    class Fake:
        def complete(self, task, prompt):
            calls.append(task)
            request = json.loads(prompt)
            assert "private-voice-id" not in prompt
            assert request["context"]["persona"]["persona_id"] == "c3_a"
            assert request["context"]["facts"]["subject"].startswith("Canon")
            if len(calls) in (1, 5):
                assert request["context"]["persona"]["speech_samples"] == persona.speech_samples
                assert not any(word in prompt for word in triggers)
                assert "schema" not in request and "platform" not in request["context"]
                assert "语音" in prompt and "同行" in prompt
                assert "绝不在结尾强行转折介绍 OS Optics" in prompt and "工具实测" in prompt
                if len(calls) > 1:
                    assert "需复核光圈" in request["rejection_reasons"][0]
                return "由此可见，两个口径不一样。"
            if len(calls) in (2, 6):
                assert request["draft"] == "由此可见，两个口径不一样。"
                assert "四字格" in prompt and "定稿" not in request
                for rule in ("把/了/的/里", "塞进了一个真空腔里", "把相干时间拉到了12.6秒",
                             "基本把相干性保住了", "约X，抓出Y", "逐句默读", "确实硬", "绕不开"):
                    assert rule in request["instruction"]
                return polished
            if len(calls) in (3, 7):
                assert request["narration"] == polished and "schema" in request
                assert request["context"]["platform"] == "douyin"
                assert "3–6 秒" not in request["instruction"]
                assert "8–20 秒" in request["instruction"] and "reference_card" in request["instruction"]
                assert "逐字相同" in request["instruction"]
                return json.dumps({"segments": plan})
            assert task == "final_review"
            assert "".join(s["narration"] for s in request["script"]["segments"]) == polished
            assert not read_archive(workspace)
            if len(calls) == 4:
                return json.dumps({"passed": False, "issues": ["需复核光圈" + " ".join(triggers)]})
            return '```json\n{"passed":true,"issues":[]}\n```'

    result = generate_script(
        workspace, settings, Fake(), script_id="new", topic_id=script.topic_id, platform="douyin"
    )
    assert calls == ["script", "script", "script", "final_review"] * 2
    assert result.narration == script.narration
    assert read_archive(workspace)[0].script_id == result.script_id


@pytest.mark.parametrize("change", ["digit", "punctuation", "space", "reorder", "missing"])
def test_storyboard_retries_only_visuals(workspace, settings, script, plan, change):
    plan[0]["narration"] = "哎，RF85 F1.2 写的是82毫米。"
    original = "".join(shot["narration"] for shot in plan)
    altered = [shot.copy() for shot in plan]
    if change == "reorder":
        altered.reverse()
    elif change == "missing":
        altered[1]["narration"] = altered[1]["narration"][1:]
    else:
        before, after = {"digit": ("82", "85"), "punctuation": ("，", "！"), "space": (" ", "")}[
            change
        ]
        altered[0]["narration"] = altered[0]["narration"].replace(before, after)
    calls = []

    class Fake:
        def complete(self, task, prompt):
            calls.append(task)
            if len(calls) == 1:
                return "先聊聊镜头。"
            if len(calls) == 2:
                return original
            if len(calls) in (3, 4):
                request = json.loads(prompt)
                assert request["narration"] == original
                if len(calls) == 4:
                    assert "改动了定稿" in request["rejection_reasons"][0]
                    assert read_archive(workspace) == []
                return json.dumps({"segments": altered if len(calls) == 3 else plan})
            return '{"passed":true,"issues":[]}'

    result = generate_script(
        workspace, settings, Fake(), script_id="cut", topic_id=script.topic_id, platform="douyin"
    )
    assert calls == ["script"] * 4 + ["final_review"]
    assert "".join(shot.narration for shot in result.segments) == original


def test_unusable_plan_never_reaches_review(workspace, settings, script, plan):
    plan[0]["motion"] = "media_showcase"
    transcript = "".join(s.narration for s in script.segments)

    class Broken:
        def complete(self, task, prompt):
            assert task == "script"
            if "narration" in json.loads(prompt):
                return json.dumps({"segments": plan})
            return transcript

    with pytest.raises(ValueError, match="来源地址"):
        generate_script(
            workspace,
            settings,
            Broken(),
            script_id="broken",
            topic_id=script.topic_id,
            platform="douyin",
            attempts=2,
        )
    assert read_archive(workspace) == []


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


def test_automatic_card_is_c2_only_and_not_spoken(plan):
    class RouterStub:
        def complete(self, task, prompt):
            return json.dumps({
                "segments": plan,
                "reference_card": {"paper_title": "A paper", "journal": "Journal (2024)"},
            })

    locked = "".join(shot["narration"] for shot in plan)
    context = {"category": "c2", "facts": {"sources": []}}
    draft = _storyboard(RouterStub(), context, locked, [])
    assert draft.reference_card.duration_ms == 2000 and draft.reference_card.tools == ["os-optics"]
    assert "".join(shot.narration for shot in draft.segments) == locked
    with pytest.raises(ValueError, match="c2"):
        _storyboard(RouterStub(), {**context, "category": "c3"}, locked, [])
