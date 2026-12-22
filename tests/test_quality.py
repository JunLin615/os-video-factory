from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from core.models import TopicItem
from core.quality_gate import (
    check_script,
    compare,
    fingerprint,
    inspect_script,
    language_issues,
    read_archive,
    validate_archive,
)
from core.quality_gate.topics import check_claims, claim_topic, load_topics
from core.storage import write_json


def test_mutual_exclusion_with_normalized_title(workspace, settings):
    item = load_topics(workspace, settings)["rf85_spherical"]
    duplicate = item.model_copy(
        update={"topic_id": "new", "title": item.title.lower() + "！", "claimed_by_persona": "c3_b"}
    )
    with pytest.raises(ValueError, match="冲突"):
        check_claims([item, duplicate], settings)
    check_claims(
        [item, duplicate.model_copy(update={"category": "c5", "claimed_by_persona": "c5_a"})],
        settings,
    )
    with pytest.raises(ValueError, match="分类"):
        check_claims([item.model_copy(update={"claimed_by_persona": "c5_b"})], settings)


def test_competing_workers(workspace, settings):
    topic = TopicItem(topic_id="laser", title="激光准直误差", category="c5", pool_type="pulse")
    write_json(workspace / "data/topics/laser.json", topic.model_dump())

    def claim(persona):
        try:
            return claim_topic(workspace, settings, "laser", persona).claimed_by_persona
        except ValueError:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(claim, ["c5_a", "c5_b"]))
    assert results.count(None) == 1
    winner = next(r for r in results if r)
    assert claim(winner) == winner
    assert load_topics(workspace, settings)["laser"].claimed_by_persona == winner


@pytest.mark.parametrize(
    "text",
    [
        "家人们，谁懂啊！",
        "今天我们一起聊聊像差。",
        "三分钟带你看懂光路。",
        "综 上 所 述",
        "如果光斑大就调焦。如果光斑小就松手。如果发散就重来。如果会聚就结束。",
        "先测量口径。先测量通光孔。先测量焦距。先测量半径。",
        "光学{企业名}",
        "无脑优化",
        "红光先到，绿光紧随其后。",
        "由此可见，结果一致。",
        "不仅如此，还有像散。",
        "归根结底是焦距变了。",
        "不难发现边角更暗。",
        "为啥呢？怎么测？谁来测？把图卡放平。",
        "这个指标确实硬。",
        "继续放大就撞墙。",
        "应用边界摆在明面上。",
        "回头看，这个方案绕不开标定。",
        "正面硬刚刷新率天花板。",
        "往前冲规模。",
        "差几毫米?\n为啥？\n靠谱吗？",
    ],
)
def test_tone(text, settings):
    assert language_issues(text, settings.rules, settings.personas["c3_a"].banned)


@pytest.mark.parametrize(
    "text",
    [
        "为啥呢？你把镜头转过来看看。",
        "偏了？？？偏多少？图卡的右上角已经快看不清了。好点了吗？",
        "八十五除以多少？光圈开到一点二。怎么了？",
        "焦距和入瞳直径之间隔了个什么数？镜头前面那块玻璃有多大？为啥呢？",
    ],
)
def test_natural_questions_are_allowed(settings, text):
    assert not language_issues(text, settings.rules, [])


def test_cross_platform_and_time_window(script, settings):
    now = datetime.now(UTC)
    old = script.model_copy(
        update={"script_id": "expired", "created_at": now - timedelta(days=30, seconds=1)}
    )
    other = script.model_copy(
        update={
            "script_id": "other",
            "persona_id": "c3_b",
            "platform": "bilibili",
            "created_at": now - timedelta(days=30),
        }
    )
    assert check_script(script, [old], settings, now=now).passed
    result = check_script(script, [old, other], settings, now=now)
    assert not result.passed and result.closest.script_id == "other"
    assert result.closest.jaccard == result.closest.cosine == 1


def test_independent_similarity_signals(script, settings):
    a = fingerprint("色差 折射率 光阑 干涉 准直", 4, settings.pronunciation)
    b = fingerprint("准直 干涉 光阑 折射率 色差", 4, settings.pronunciation)
    j, c = compare(a, b)
    assert j < 0.3 and c == 1
    previous = script.model_copy(deep=True, update={"script_id": "prev"})
    previous.segments[0].narration += "紫外区域。"
    cfg = settings.rules.dedup
    cfg.cosine, cfg.jaccard = 1, 0.1
    decision = check_script(script, [previous], settings)
    assert not decision.passed and decision.closest.cosine < 1
    cfg.cosine, cfg.jaccard = 0.1, 1
    assert not check_script(script, [previous], settings).passed


def test_archive_atomic_and_no_duplicate(workspace, script, settings):
    assert inspect_script(workspace, settings, script, archive=True).passed
    assert inspect_script(workspace, settings, script).passed
    changed = script.model_copy(deep=True)
    changed.segments[0].narration = "不同稿"
    with pytest.raises(ValueError, match="已存在"):
        inspect_script(workspace, settings, changed)
    duplicate = script.model_copy(update={"script_id": "copy", "platform": "bilibili"})
    assert not inspect_script(workspace, settings, duplicate, archive=True).passed
    assert len(read_archive(workspace)) == 1
    write_json(workspace / "data/archive_scripts/copy.json", duplicate.model_dump(mode="json"))
    with pytest.raises(ValueError, match="重复"):
        validate_archive(workspace, settings, load_topics(workspace, settings))


def test_wrong_owner_cannot_archive(workspace, settings, script):
    script.persona_id = "c3_b"
    with pytest.raises(ValueError, match="认领"):
        inspect_script(workspace, settings, script, archive=True)


def test_duplicate_owner_field_fails(workspace, settings):
    path = workspace / "data/topics/rf85_spherical.json"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("{", '{"claimed_by_persona":"c3_b",', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 键重复"):
        load_topics(workspace, settings)


def test_missing_archive_date_is_rejected(workspace, script):
    write_json(
        workspace / "data/archive_scripts/undated.json",
        script.model_dump(mode="json", exclude={"created_at"}),
    )
    with pytest.raises(ValueError, match="created_at"):
        read_archive(workspace)
