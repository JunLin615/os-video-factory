"""Offline upload checks, copy-ready text and portable per-platform folders."""

import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Self
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from pydantic import Field, field_validator, model_validator

from core.config import PUBLISH_DEFAULTS, Settings
from core.models import Contract, Id, Platform, Text
from core.quality_gate import language_issues
from core.storage import read_json, write_json

PLATFORM_DIRS = {
    "douyin": "抖音_douyin",
    "bilibili": "B站_bilibili",
    "weixin_channels": "视频号_weixin",
}
COPY_FILE = "发布文案_直接复制.txt"
INDEX_FILE = "00_总发布清单.md"
TIMESTAMP = r"(?:[0-9]{2}:)?[0-5][0-9]:[0-5][0-9]"


class ChapterMark(Contract):
    time: str = Field(pattern=rf"^{TIMESTAMP}$")
    label: Text = Field(pattern=r"^[^\r\n]+$")


class PublishKit(Contract):
    video_id: Id
    topic_id: Id
    persona_id: Id
    platform: Platform
    video_file: Text
    cover_file: Text
    alt_cover_files: list[Text] = Field(default_factory=list)
    title: str | None = None
    short_title: str | None = None
    category: str | None = None
    description: Text
    tags: list[Text]
    chapters: list[ChapterMark] = Field(default_factory=list)
    pinned_comment: str | None = None
    doi: str | None = None
    paper_title: str | None = None
    notes: str | None = None

    @field_validator("short_title", mode="before")
    @classmethod
    def single_line(cls, value):
        # Contract strips whitespace, including a trailing line break.
        if isinstance(value, str) and re.search(r"[\r\n\v\f\x85\u2028\u2029]", value):
            raise ValueError("短标题不能换行")
        return value

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, tags: list[str]) -> list[str]:
        cleaned = [tag.lstrip("#＃").strip() for tag in tags]
        if any(not tag or re.search(r"[#＃,\r\n]", tag) for tag in cleaned):
            raise ValueError("每项须为一个非空标签")
        if len({tag.casefold() for tag in cleaned}) != len(cleaned):
            raise ValueError("标签重复")
        return cleaned

    @model_validator(mode="after")
    def upload_fields(self) -> Self:
        limits = PUBLISH_DEFAULTS[self.platform]
        if limits.title_required and not self.title:
            raise ValueError("标题必填")
        if limits.title_max and len(self.title or "") > limits.title_max:
            raise ValueError(f"标题不能超过 {limits.title_max} 字")
        if limits.category_required and not self.category:
            raise ValueError("推荐分区必填")
        low, high = limits.short_title_min, limits.short_title_max
        if limits.short_title_required and not self.short_title:
            raise ValueError("短标题必填")
        if self.short_title and low and high:
            if not low <= len(self.short_title) <= high:
                raise ValueError(f"短标题须为 {low}–{high} 字")
            if not re.fullmatch(r"[^\W_]+(?:[ .-][^\W_]+)*", self.short_title):
                raise ValueError("短标题请去掉多余的特殊符号")
        if len(self.description) > limits.description_max:
            raise ValueError(f"简介或描述不能超过 {limits.description_max} 字")
        if self.chapters and not limits.chapters_allowed:
            raise ValueError("只有 B 站简介支持章节")
        if not limits.tags_min <= len(self.tags) <= limits.tags_max:
            raise ValueError(f"标签须有 {limits.tags_min}–{limits.tags_max} 个")
        if any(len(tag) > limits.tag_max for tag in self.tags):
            raise ValueError(f"单个标签不能超过 {limits.tag_max} 字")
        return self


def _hashtags(kit: PublishKit) -> str:
    return " ".join(f"#{tag}" for tag in kit.tags)


def _upload_description(kit: PublishKit) -> str:
    if kit.platform != "bilibili":
        return f"{kit.description}\n\n{_hashtags(kit)}"
    if kit.chapters and not re.search(rf"(?<![0-9:]){TIMESTAMP}(?![0-9:])", kit.description):
        timeline = "\n".join(f"{mark.time} {mark.label}" for mark in kit.chapters)
        return f"{kit.description}\n\n{timeline}"
    return kit.description


def validate_publish_kit(
    kit: PublishKit,
    settings: Settings,
    *,
    base_dir: Path | None = None,
    extra_banned: list[str] | None = None,
) -> list[str]:
    issues = []
    persona = settings.personas.get(kit.persona_id)
    if persona is None:
        issues.append(f"未知人设 {kit.persona_id}")
    banned = (persona.banned if persona else []) + (extra_banned or [])
    # Check fields separately. Tags and chapter labels are not consecutive sentences.
    fields = {
        "title": kit.title,
        "short_title": kit.short_title,
        "description": kit.description,
        "pinned_comment": kit.pinned_comment,
        **{f"tags[{i}]": tag for i, tag in enumerate(kit.tags)},
        **{f"chapters[{i}].label": mark.label for i, mark in enumerate(kit.chapters)},
    }
    for name, value in fields.items():
        if value:
            for msg in language_issues(value, settings.rules, banned):
                if name not in {"description", "pinned_comment"} and msg.startswith("句式单一"):
                    continue
                issues.append(f"{name}: {msg}")

    limits = settings.platforms[kit.platform].publishing or PUBLISH_DEFAULTS[kit.platform]
    if len(_upload_description(kit)) > limits.description_max:
        issues.append(f"description: 拼入话题或章节后超过 {limits.description_max} 字")
    sources = (kit.description, kit.pinned_comment or "")
    if kit.doi and not any(kit.doi.casefold() in text.casefold() for text in sources):
        issues.append(f"简介或置顶评论中缺少 DOI {kit.doi}")
    if base_dir is not None:
        if Path(kit.video_file).suffix.lower() != ".mp4":
            issues.append("video_file: 需要 MP4 成片")
        files = [kit.video_file, kit.cover_file, *kit.alt_cover_files]
        for name in files:
            path = base_dir / name
            try:
                if not path.is_file() or not path.stat().st_size:
                    issues.append(f"文件不存在或为空 {name}")
            except (OSError, ValueError) as exc:
                issues.append(f"无法检查文件 {name}: {exc}")
    return issues


def inspect_publish_kit(
    path: Path, settings: Settings, *, extra_banned: list[str] | None = None
) -> tuple[PublishKit | None, list[str]]:
    """Report malformed JSON alongside content and media errors in a multi-file run."""
    try:
        kit = PublishKit.model_validate(read_json(path))
    except (OSError, ValueError) as exc:
        return None, [str(exc)]
    return kit, validate_publish_kit(kit, settings, base_dir=path.parent, extra_banned=extra_banned)


def _is_card(name: str) -> bool:
    return bool(re.search(r"6[x×_-]7", Path(name).stem, re.IGNORECASE))


def render_copy_txt(kit: PublishKit) -> str:
    description = _upload_description(kit)
    if kit.platform == "bilibili":
        sections = [
            ("标题（直接复制）", kit.title),
            ("推荐分区", kit.category),
            ("简介（整段直接复制，含章节与出处）", description),
            ("标签（英文逗号分隔 / 逐行备用）", ",".join(kit.tags) + "\n\n" + "\n".join(kit.tags)),
        ]
    else:
        if kit.platform == "douyin":
            sections = [
                ("作品标题（选填，30字内）", kit.title),
                ("作品描述 + 话题（整段直接复制）", description),
            ]
        else:
            sections = [
                ("短标题（6-16字，直接复制）", kit.short_title),
                ("视频描述 + 话题（整段直接复制）", description),
            ]
        sections.append(("话题标签（单独备用）", _hashtags(kit)))

    aspect = PUBLISH_DEFAULTS[kit.platform].cover_aspect
    files = [f"成片  {kit.video_file}", f"{aspect} 主封面  {kit.cover_file}"]
    for name in kit.alt_cover_files:
        card = kit.platform == "weixin_channels" and _is_card(name)
        files.append(f"6:7 卡片封面（转发和推荐流）  {name}" if card else f"辅助封面  {name}")
    if kit.platform == "weixin_channels" and not any(map(_is_card, kit.alt_cover_files)):
        files.append("转发和推荐流使用 6:7 卡片，请预览主封面的裁切效果。")
    sections.extend([("可选置顶评论", kit.pinned_comment), ("配套文件", "\n".join(files))])
    return "\n\n".join(f"【{label}】\n{value or ''}" for label, value in sections) + "\n"


def _write_entry(kit: PublishKit, source: Path, folder: Path) -> None:
    folder.mkdir(parents=True)

    def copy(name: str, stem: str) -> str:
        target = stem + Path(name).suffix.lower()
        shutil.copyfile(source / name, folder / target)
        return target

    aspect = PUBLISH_DEFAULTS[kit.platform].cover_aspect.replace(":", "x")
    alternatives = []
    for i, name in enumerate(kit.alt_cover_files, 1):
        card = kit.platform == "weixin_channels" and _is_card(name)
        stem = "卡片封面_6x7" if card else "辅助封面"
        alternatives.append(copy(name, f"{stem}_{i:02d}"))
    packaged = kit.model_copy(
        update={
            "video_file": copy(kit.video_file, f"成片_{kit.video_id}"),
            "cover_file": copy(kit.cover_file, f"主封面_{aspect}"),
            "alt_cover_files": alternatives,
        }
    )
    write_json(folder / "publish_kit.json", packaged.model_dump(mode="json"))
    (folder / COPY_FILE).write_text(render_copy_txt(packaged), encoding="utf-8", newline="\n")


def _write_batch(entries: list[tuple[Path, PublishKit]], root: Path, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        f"1. 按平台和主题打开文件夹，先选成片和主封面，再打开「{COPY_FILE}」。",
        "2. 只复制字段名下的内容，空栏跳过。抖音和视频号的整段描述已含话题，别重复添加。",
        "3. B 站标签任选逗号版或逐行版。发布后按需置顶评论，出处在评论里时记得一并发出。",
    ]
    topics = Counter((kit.platform, kit.topic_id.casefold()) for _, kit in entries)
    for platform, dirname in PLATFORM_DIRS.items():
        group = [(path, kit) for path, kit in entries if kit.platform == platform]
        if not group:
            continue
        lines.extend(
            [
                "",
                f"## {dirname.split('_')[0]}",
                "",
                "| 主题 | 人设 | 标题或短标题 | 配套文件 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for path, kit in group:
            relative = Path(dirname) / kit.topic_id
            if topics[platform, kit.topic_id.casefold()] > 1:
                relative /= kit.video_id
            _write_entry(kit, path.parent, root / relative)
            headline = kit.short_title if platform == "weixin_channels" else kit.title
            headline = " ".join((headline or "（未填）").splitlines()).replace("|", r"\|")
            lines.append(
                f"| {kit.topic_id} | {kit.persona_id} | {headline} | "
                f"[{kit.video_id}]({relative.as_posix()}/{COPY_FILE}) |"
            )
    (root / INDEX_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _archive(root: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = destination.parent / f".{destination.name}.{uuid4().hex[:8]}.part"
    try:
        with ZipFile(archive, "w") as zf:
            for path in sorted(root.rglob("*")):
                if path.is_file() and path != archive:
                    media = path.suffix.lower() in {".mp4", ".png", ".jpg", ".jpeg"}
                    zf.write(path, path.relative_to(root), ZIP_STORED if media else ZIP_DEFLATED)
        archive.rename(destination)
    finally:
        if archive.exists():
            archive.unlink(missing_ok=True)


def bundle_publish_batch(
    kit_paths: list[Path],
    out_dir: Path,
    *,
    settings: Settings,
    zip_path: Path | None = None,
    batch_title: str = "发布配套包",
    extra_banned: list[str] | None = None,
) -> dict:
    """Preflight every input before creating any deliverable."""
    if not kit_paths:
        raise ValueError("未找到 publish_kit.json")
    entries, errors = [], []
    seen = set()
    for path in kit_paths:
        kit, issues = inspect_publish_kit(path, settings, extra_banned=extra_banned)
        if kit is not None:
            key = kit.platform, kit.video_id.casefold()
            if key in seen:
                issues.append(f"同平台视频 ID 重复 {kit.video_id}")
            seen.add(key)
            entries.append((path, kit))
        errors.extend(f"{path}: {msg}" for msg in issues)
    if errors:
        raise ValueError("\n".join(errors))
    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"输出目录非空 {out_dir}")
    if zip_path is not None:
        zip_path = zip_path.resolve()
        if zip_path.exists() or zip_path == out_dir or zip_path.suffix.lower() != ".zip":
            raise ValueError(f"请指定未使用的 .zip 文件名 {zip_path}")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Use a normal sibling staging folder instead of TemporaryDirectory (0o700) so moved
    # files inherit the destination folder's normal Windows ACLs.
    staging = out_dir.parent / f".staging-{uuid4().hex[:8]}"
    staging.mkdir()
    try:
        _write_batch(entries, staging, batch_title)
        out_dir.mkdir(exist_ok=True)
        for item in staging.iterdir():
            item.rename(out_dir / item.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if zip_path is not None:
        _archive(out_dir, zip_path)
    return {
        "ok": True,
        "count": len(entries),
        "out_dir": str(out_dir),
        "manifest": str(out_dir / INDEX_FILE),
        "zip_path": str(zip_path) if zip_path is not None else None,
    }
