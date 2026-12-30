import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from core.cli import app
from core.config import PlatformProfile, PublishLimits
from core.dispatch import (
    ChapterMark,
    PublishKit,
    bundle_publish_batch,
    render_copy_txt,
    validate_publish_kit,
)
from core.storage import read_model, write_json

runner = CliRunner()
WEIXIN = "weixin_channels"
TAGS = ["光学", "成像", "镜头"]
COPY_FILE = "发布文案_直接复制.txt"


def make_kit(platform="douyin", **changes):
    data = {
        "video_id": "focus_01",
        "topic_id": "focus",
        "persona_id": "c2",
        "platform": platform,
        "video_file": "media/final.mp4",
        "cover_file": "cover.jpg",
        "description": "把镜头往前挪了一毫米，光斑就变大了。",
        "tags": TAGS,
    }
    if platform == "bilibili":
        data.update(title="镜头移动时光斑怎么变", category="科学科普")
    if platform == WEIXIN:
        data.update(short_title="镜头离焦时的光斑", alt_cover_files=["cover_6x7.png"])
    return PublishKit.model_validate({**data, **changes})


def save_kit(root: Path, kit: PublishKit) -> Path:
    folder = root / kit.platform / kit.video_id
    path = folder / "publish_kit.json"
    write_json(path, kit.model_dump(mode="json"))
    for name in [kit.video_file, kit.cover_file, *kit.alt_cover_files]:
        media = folder / name
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(name.encode())
    return path


def test_config_strict_and_optional(settings):
    profile = settings.platforms[WEIXIN]
    assert profile.publishing.short_title_required
    assert profile.publishing.cover_crop == "6:7"
    assert settings.platforms["douyin"].publishing.cover_crop == "3:4"
    assert settings.platforms["bilibili"].publishing.chapters_allowed
    old = PlatformProfile.model_validate(profile.model_dump(exclude={"publishing"}))
    assert old.publishing is None
    for bad in ({"tags_min": 6}, {"tags_max": "5"}, {"typo": 1}, {"short_title_min": 17}):
        with pytest.raises(ValidationError):
            PublishLimits.model_validate({**profile.publishing.model_dump(), **bad})


@pytest.mark.parametrize(
    "platform,changes",
    [
        ("douyin", {"title": "光" * 31}),
        ("douyin", {"tags": list("一二三四五六")}),
        ("douyin", {"description": "光" * 1001}),
        ("bilibili", {"title": "光" * 81}),
        ("bilibili", {"title": "  "}),
        ("bilibili", {"category": None}),
        ("bilibili", {"category": "  "}),
        ("bilibili", {"description": "光" * 2001}),
        ("bilibili", {"tags": list("一二三四五六七八九十光")}),
        (WEIXIN, {"short_title": None}),
        (WEIXIN, {"short_title": "光" * 5}),
        (WEIXIN, {"short_title": "光" * 17}),
        (WEIXIN, {"short_title": "镜头离焦\n时的光斑"}),
        (WEIXIN, {"short_title": "镜头离焦时的光斑\r\n"}),
        (WEIXIN, {"short_title": "★镜头离焦时的光斑★"}),
        (WEIXIN, {"description": "光" * 1001}),
        (WEIXIN, {"tags": list("一二三四五六")}),
    ],
)
def test_platform_rejections(platform, changes):
    with pytest.raises(ValidationError):
        make_kit(platform, **changes)


@pytest.mark.parametrize("platform", ["douyin", "bilibili", WEIXIN])
def test_tags(platform):
    for tags in (TAGS[:2], [*TAGS, " #光学 "], [*TAGS, "#"], [*TAGS, "#" + "光" * 21]):
        with pytest.raises(ValidationError):
            make_kit(platform, tags=tags)
    assert make_kit(platform, tags=[" ##光学 ", "＃成像", "镜头"]).tags == TAGS


def test_inclusive_limits():
    assert make_kit().title is None
    assert make_kit(title="  " + "光" * 30 + "  ").title == "光" * 30
    assert make_kit("bilibili", title="光" * 80, tags=list("一二三四五六七八九十"))
    for n in (6, 16):
        assert make_kit(WEIXIN, short_title=" 光" + "学" * (n - 1) + " ").short_title
    assert make_kit(tags=[*TAGS, "#" + "光" * 20, "光斑"])


@pytest.mark.parametrize("time", ["1:00", "00:60", "01:61:00", "01:00:03.5", "开头"])
def test_invalid_chapter(time):
    with pytest.raises(ValidationError):
        ChapterMark(time=time, label="测量")


@pytest.mark.parametrize(
    "platform,field,bad",
    [
        ("douyin", "title", "来算账"),
        (WEIXIN, "short_title", "光斑这样才算得清"),
        ("bilibili", "description", "不是光圈变了，而是焦距变了。"),
        ("douyin", "tags", [*TAGS, "#算账"]),
        ("douyin", "pinned_comment", "这套镜头即将量产"),
        ("douyin", "description", "如果离焦就变大。如果合焦就变小。如果遮挡就变暗。如果移开就变亮。"),
        ("bilibili", "chapters", [{"time": "00:00", "label": "算账"}]),
    ],
)
def test_language_checks(settings, platform, field, bad):
    issues = validate_publish_kit(make_kit(platform, **{field: bad}), settings)
    assert any(issue.startswith(field) for issue in issues)


def test_bans_and_independent_short_fields(settings):
    kit = make_kit(title="为什么？", tags=["光斑大小", "光斑形状", "光斑中心", "光斑位置"])
    assert validate_publish_kit(kit, settings) == []
    labels = make_kit(title="MTFa.MTFb.MTFc.MTFd")
    assert validate_publish_kit(labels, settings) == []
    assert "禁用词 光斑位置" in str(validate_publish_kit(kit, settings, extra_banned=["光斑位置"]))
    assert validate_publish_kit(make_kit(persona_id="unknown"), settings)


def test_source_and_files(settings, tmp_path):
    doi = "10.0000/example"
    kit = make_kit(WEIXIN, doi=doi)
    assert "DOI" in str(validate_publish_kit(kit, settings))
    assert not validate_publish_kit(make_kit(doi=doi, description=f"原文见 {doi}"), settings)
    kit = make_kit(WEIXIN, doi=doi, pinned_comment=f"原文见 {doi}")
    folder = save_kit(tmp_path, kit).parent
    assert not validate_publish_kit(kit, settings, base_dir=folder)
    (folder / kit.video_file).write_bytes(b"")
    (folder / kit.cover_file).unlink()
    (folder / kit.alt_cover_files[0]).write_bytes(b"")
    issues = validate_publish_kit(kit, settings, base_dir=folder)
    assert len(issues) == 3
    wrong_video = make_kit(video_file="cover.jpg")
    assert "MP4" in str(validate_publish_kit(wrong_video, settings, base_dir=folder))


def test_copy_vertical():
    for platform, heading, body in [
        ("douyin", "【作品标题（选填，30字内）】", "作品描述"),
        (WEIXIN, "【短标题（6-16字，直接复制）】", "视频描述"),
    ]:
        kit = make_kit(platform, pinned_comment="测量时固定了光圈。")
        txt = render_copy_txt(kit)
        assert txt.startswith(heading + "\n" + (kit.short_title or ""))
        assert f"【{body} + 话题（整段直接复制）】\n{kit.description}\n\n#光学 #成像 #镜头" in txt
        assert "【话题标签（单独备用）】\n#光学 #成像 #镜头" in txt
        assert "【可选置顶评论】\n测量时固定了光圈。" in txt
        assert "【配套文件】" in txt and kit.video_file in txt and "9:16" in txt
        assert "None" not in txt
    assert "6:7" in txt and "cover_6x7.png" in txt


def test_copy_bilibili():
    marks = [ChapterMark(time="00:00", label="光路"), ChapterMark(time="01:02:03", label="测量")]
    kit = make_kit("bilibili", chapters=marks)
    txt = render_copy_txt(kit)
    assert f"【标题（直接复制）】\n{kit.title}\n\n【推荐分区】\n{kit.category}" in txt
    assert f"【简介（整段直接复制，含章节与出处）】\n{kit.description}\n\n00:00 光路\n01:02:03 测量" in txt
    assert "【标签（英文逗号分隔 / 逐行备用）】\n光学,成像,镜头\n\n光学\n成像\n镜头" in txt
    assert "【可选置顶评论】" in txt and "16:9" in txt
    existing = make_kit("bilibili", description="00:00 光路", chapters=marks)
    assert render_copy_txt(existing).count("00:00") == 1


def test_final_copy_length(settings):
    assert not validate_publish_kit(make_kit(description="光" * 987), settings)
    assert validate_publish_kit(make_kit(description="光" * 988), settings)
    assert not validate_publish_kit(make_kit("bilibili", description="光" * 2000), settings)
    marks = [ChapterMark(time="00:00", label="光路")]
    too_long = make_kit("bilibili", description="光" * 2000, chapters=marks)
    assert validate_publish_kit(too_long, settings)


def test_batch_portable_copy_and_zip(settings, tmp_path):
    dirs = {"douyin": "抖音_douyin", "bilibili": "B站_bilibili", WEIXIN: "视频号_weixin"}
    paths = [save_kit(tmp_path, make_kit(p)) for p in dirs]
    out, archive = tmp_path / "out", tmp_path / "out.zip"
    report = bundle_publish_batch(paths, out, settings=settings, zip_path=archive, batch_title="离焦")
    assert report["count"] == 3
    index = (out / "00_总发布清单.md").read_text(encoding="utf-8")
    assert index.startswith("# 离焦")
    with ZipFile(archive) as zf:
        assert zf.testzip() is None
        assert set(zf.namelist()) == {
            p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
        }
        for info in zf.infolist():
            media = info.filename.endswith((".mp4", ".png", ".jpg"))
            assert info.compress_type == (ZIP_STORED if media else ZIP_DEFLATED)
    for platform, dirname in dirs.items():
        folder = out / dirname / "focus"
        assert f"{dirname}/focus/{COPY_FILE}" in index
        kit = read_model(folder / "publish_kit.json", PublishKit)
        assert kit.platform == platform
        assert not validate_publish_kit(kit, settings, base_dir=folder)
        assert (folder / kit.video_file).read_bytes() == b"media/final.mp4"
        assert (folder / COPY_FILE).read_text(encoding="utf-8") == render_copy_txt(kit)
        if platform == WEIXIN:
            assert "6x7" in kit.alt_cover_files[0]


def test_batch_preflight_and_same_topic(settings, tmp_path):
    first = save_kit(tmp_path, make_kit())
    other = save_kit(tmp_path, make_kit(video_id="focus_02", title="镜头位置"))
    out, archive = tmp_path / "out", tmp_path / "out.zip"
    with pytest.raises(ValueError, match="镜头位置"):
        bundle_publish_batch(
            [first, other], out, settings=settings, zip_path=archive, extra_banned=["镜头位置"]
        )
    with pytest.raises(ValueError, match="重复"):
        bundle_publish_batch([first, first], out, settings=settings)
    assert not out.exists() and not archive.exists()
    bundle_publish_batch([first, other], out, settings=settings)
    assert len(list((out / "抖音_douyin/focus").glob("*/publish_kit.json"))) == 2
    with pytest.raises(FileExistsError):
        bundle_publish_batch([first], out, settings=settings)


def test_cli_reports_and_scan(tmp_path):
    root, out, archive = tmp_path / "input", tmp_path / "out", tmp_path / "batch.zip"
    path = save_kit(root, make_kit())
    other = save_kit(root, make_kit(WEIXIN))
    result = runner.invoke(app, ["check-publish-kit", str(path)])
    assert result.exit_code == 0 and json.loads(result.stdout)["ok"]
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    result = runner.invoke(app, ["check-publish-kit", str(path), str(other), str(bad)])
    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert not report["ok"] and [row["ok"] for row in report["results"]] == [True, True, False]
    args = ["bundle-publish-kit", str(root), str(path), "--out", str(out), "--zip", str(archive)]
    assert runner.invoke(app, args + ["--extra-banned", "光斑"]).exit_code == 1
    assert not out.exists()
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and json.loads(result.stdout)["count"] == 2
    assert archive.is_file() and len(list(out.rglob(COPY_FILE))) == 2
