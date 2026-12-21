"""One topic per JSON file. Claiming serializes validation and replacement."""

import re
import unicodedata
from pathlib import Path

from core.config import Settings
from core.models import FactPack, TopicItem
from core.storage import ledger_lock, read_model, write_json


def topic_key(title: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", title).casefold())


def check_claims(topics: list[TopicItem], settings: Settings) -> None:
    ids, titles = set(), set()
    for item in topics:
        owner = item.claimed_by_persona
        if owner:
            persona = settings.personas.get(owner)
            if not persona or persona.category != item.category:
                raise ValueError(f"{item.topic_id} 认领人不存在或分类不匹配 {owner}")
        key = (item.category, topic_key(item.title))
        if not key[1] or item.topic_id.casefold() in ids or key in titles:
            raise ValueError(f"选题 ID 或类内标题冲突 {item.topic_id} {item.title}")
        ids.add(item.topic_id.casefold())
        titles.add(key)


def load_topics(root: Path, settings: Settings) -> dict[str, TopicItem]:
    topics = [read_model(p, TopicItem) for p in sorted((root / "data/topics").rglob("*.json"))]
    check_claims(topics, settings)
    return {t.topic_id: t for t in topics}


def check_facts(root: Path, topics: dict[str, TopicItem]) -> dict[str, FactPack]:
    packs = {}
    for path in sorted((root / "data/fact_packs").rglob("*.json")):
        fact = read_model(path, FactPack)
        topic = topics.get(fact.topic_id)
        if (
            not topic
            or topic.fact_pack_id not in (None, fact.fact_pack_id)
            or fact.fact_pack_id in packs
        ):
            raise ValueError(f"事实包引用冲突 {path}")
        packs[fact.fact_pack_id] = fact
    for topic in topics.values():
        if topic.fact_pack_id and (
            topic.fact_pack_id not in packs or packs[topic.fact_pack_id].topic_id != topic.topic_id
        ):
            raise ValueError(f"选题引用的事实包不匹配 {topic.topic_id}")
    return packs


def claim_topic(root: Path, settings: Settings, topic_id: str, persona_id: str) -> TopicItem:
    directory = root / "data/topics"
    with ledger_lock(directory):
        records = [(p, read_model(p, TopicItem)) for p in directory.rglob("*.json")]
        check_claims([item for _, item in records], settings)
        for path, item in records:
            if item.topic_id != topic_id:
                continue
            if item.claimed_by_persona not in (None, persona_id):
                raise ValueError(f"{topic_id} 已由 {item.claimed_by_persona} 认领")
            claimed = TopicItem.model_validate(
                {**item.model_dump(), "claimed_by_persona": persona_id}
            )
            check_claims([claimed], settings)
            write_json(path, claimed.model_dump(mode="json"))
            return claimed
    raise ValueError(f"未知选题 {topic_id}")
