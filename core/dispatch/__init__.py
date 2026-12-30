"""Portable, immutable release folders and automatic, auditable 48-hour decisions."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from core.config import Scoring
from core.dispatch.publish_kit import (
    ChapterMark as ChapterMark,
    PublishKit as PublishKit,
    bundle_publish_batch as bundle_publish_batch,
    inspect_publish_kit as inspect_publish_kit,
    render_copy_txt as render_copy_txt,
    validate_publish_kit as validate_publish_kit,
)
from core.models import Decision, DispatchManifest, Metrics48hRecord
from core.storage import ledger_lock, read_json, read_model, write_json


def release_copy(item: DispatchManifest) -> str:
    tags = " ".join("#" + tag.lstrip("#") for tag in item.tags)
    return (
        "\n\n".join(
            [
                f"标题\n{item.title}",
                f"简介\n{item.description}",
                f"标签\n{tags}",
                f"置顶评论\n{item.pinned_comment}",
                f"建议发布窗口\n{item.publish_start.isoformat()} — {item.publish_end.isoformat()}",
            ]
        )
        + "\n"
    )


def file_digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def package_manifest(path: Path, dist: Path = Path("dist")) -> Path:
    item = read_model(path, DispatchManifest)
    source = (path.parent / item.video_path).resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".mp4" or source.stat().st_size == 0:
        raise ValueError("需要非空 MP4 成片")
    target = (
        dist
        / item.publish_start.date().isoformat()
        / item.persona_id
        / item.platform
        / item.video_id
    )
    if not target.resolve().is_relative_to(dist.resolve()):
        raise ValueError("分发路径越界")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".staging-") as tmp:
        folder = Path(tmp)
        video = folder / "video.mp4"
        shutil.copyfile(source, video)
        digest = file_digest(video)
        if item.sha256 and item.sha256 != digest:
            raise ValueError("成片校验和不匹配")
        packaged = item.model_copy(update={"video_path": video.name, "sha256": digest})
        cover = path.parent / "cover.png"
        if cover.is_file():
            shutil.copyfile(cover, folder / cover.name)
        previews = path.parent / "preview_frames"
        if previews.is_dir():
            (folder / "preview_frames").mkdir()
            for preview in previews.glob("*.png"):
                shutil.copyfile(preview, folder / "preview_frames" / preview.name)
        (folder / "copy.txt").write_text(release_copy(item), encoding="utf-8", newline="\n")
        write_json(folder / "manifest.json", packaged.model_dump(mode="json"))
        with ledger_lock(dist):
            for existing in dist.glob("*/*/*/*/manifest.json"):
                if existing.parent.name.startswith("."):
                    continue
                other = read_model(existing, DispatchManifest)
                if other.video_id.casefold() == item.video_id.casefold() or other.sha256 == digest:
                    raise ValueError(f"成片或 ID 已分发 {other.video_id}")
            if target.exists():
                raise FileExistsError(target)
            folder.rename(target)
    return target


def quality(record: Metrics48hRecord, rules: Scoring) -> float:
    if not record.views:
        return 0.0
    w = rules.weights
    return (
        w.completion * record.completion_rate
        + w.retention * record.retention_5s
        + w.interaction * min(1, record.interactions / record.views / rules.interaction_target)
        + w.follower * min(1, record.new_followers / record.views / rules.follower_target)
    )


def score_48h(records: list[Metrics48hRecord], rules: Scoring) -> list[Metrics48hRecord]:
    if len({r.batch_id for r in records}) != 1:
        raise ValueError("需要同一批次的非空 48h 数据")
    if len({r.video_id.casefold() for r in records}) != len(records):
        raise ValueError("批次含重复视频")
    decisions, contenders = {}, []
    for r in records:
        score = quality(r, rules)
        if r.campaign:
            decision = Decision.CAMPAIGN
        elif r.views >= rules.viral_views and score >= rules.viral_quality:
            decision = Decision.HEAVY
        else:
            decision = Decision.ORGANIC
            if r.views >= rules.min_views and score > 0:
                contenders.append((r, score))
        decisions[r.video_id] = decision
    # Campaigns and viral winners don't consume the small-boost quota.
    contenders.sort(key=lambda pair: (-pair[1], -pair[0].views, pair[0].video_id))
    for r, _ in contenders[: rules.top_count]:
        decisions[r.video_id] = Decision.SMALL
    return [r.model_copy(update={"decision": decisions[r.video_id]}) for r in records]


def read_batch(path: Path) -> list[Metrics48hRecord]:
    data = read_json(path)
    return TypeAdapter(list[Metrics48hRecord]).validate_python(
        data if isinstance(data, list) else [data]
    )


def save_batch(records: list[Metrics48hRecord], directory: Path) -> Path:
    path = directory / f"{records[0].batch_id}.json"
    with ledger_lock(directory):
        if path.exists() and read_batch(path) != records:
            raise ValueError(f"同批次已有不同的评级记录 {path.name}")
        write_json(path, [r.model_dump(mode="json") for r in records])
    return path
